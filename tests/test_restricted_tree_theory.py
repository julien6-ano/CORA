"""Finite checks for the two-block restricted-access tree argument.

These do not verify sub-Gaussian tails, the simulator, or complexity of the
full reconfiguration pipeline.
"""

from collections import deque
from fractions import Fraction
from itertools import combinations, product
from math import ceil, log, sqrt

import numpy as np
import pytest

from cora.constrained.features import BlockFeatures


def _adjacency(m, n, edges):
    adjacency = [[] for _ in range(m + n)]
    for pos, (left, right) in enumerate(edges):
        adjacency[left].append((m + right, pos))
        adjacency[m + right].append((left, pos))
    return adjacency


def _path(m, n, edges, left, right):
    adjacency = _adjacency(m, n, edges)
    start, end = left, m + right
    previous = {start: None}
    queue = deque([start])
    while queue and end not in previous:
        node = queue.popleft()
        for neighbor, edge in adjacency[node]:
            if neighbor not in previous:
                previous[neighbor] = (node, edge)
                queue.append(neighbor)
    if end not in previous:
        return None
    result = []
    node = end
    while node != start:
        node, edge = previous[node]
        result.append(edge)
    return result[::-1]


def _rank(rows):
    matrix = [[Fraction(int(x)) for x in row] for row in rows]
    if not matrix:
        return 0
    pivot_row = 0
    for col in range(len(matrix[0])):
        pivot = next((i for i in range(pivot_row, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[pivot_row], matrix[pivot] = matrix[pivot], matrix[pivot_row]
        scale = matrix[pivot_row][col]
        matrix[pivot_row] = [value / scale for value in matrix[pivot_row]]
        for i in range(pivot_row + 1, len(matrix)):
            scale = matrix[i][col]
            matrix[i] = [value - scale * p for value, p in zip(matrix[i], matrix[pivot_row])]
        pivot_row += 1
        if pivot_row == len(matrix):
            break
    return pivot_row


@pytest.mark.parametrize('m,n', [(2, 2), (2, 3), (3, 3)])
def test_each_accessible_tree_reconstructs_all_pairs_and_amplification(m, n):
    states = list(product(range(m), range(n)))
    features = BlockFeatures((m, n)).matrix(states).astype(int)
    state_index = {state: pos for pos, state in enumerate(states)}
    nonbaseline = states[1:]
    checked_trees = 0
    for additional in combinations(nonbaseline, m + n - 2):
        edges = [(0, 0), *additional]
        if any(_path(m, n, edges, i, j) is None for i, j in states):
            continue
        checked_trees += 1
        for target in states:
            path = _path(m, n, edges, *target)
            assert len(path) % 2 == 1
            weights = np.zeros(len(edges), dtype=int)
            for step, index in enumerate(path):
                weights[index] = 1 if step % 2 == 0 else -1
            weights[0] -= 1
            np.testing.assert_array_equal(weights @ features[[state_index[e] for e in edges]],
                                          features[state_index[target]] - features[0])
            residual = np.zeros(len(states), dtype=int)
            for pos, edge in enumerate(edges):
                residual[state_index[edge]] += weights[pos]
            residual[state_index[target]] -= 1
            residual[0] += 1
            if target not in edges:
                assert np.abs(residual).sum() == len(path) + 1
                assert np.linalg.norm(weights) <= len(path) + 1
            if target == (0, 0):
                assert not np.any(weights) and not np.any(residual)
    assert checked_trees > 0


@pytest.mark.parametrize('m,n', [(2, 2), (2, 3), (3, 3)])
def test_fewer_distinct_probes_cannot_identify_every_pair(m, n):
    states = list(product(range(m), range(n)))
    features = BlockFeatures((m, n)).matrix(states).astype(int)
    for count in range(m + n - 1):
        for indices in combinations(range(len(states)), count):
            rows = features[list(indices)] if indices else np.empty((0, features.shape[1]), dtype=int)
            rank = _rank(rows)
            contrasts = features - features[0]
            assert any(_rank([*rows, contrast]) > rank for contrast in contrasts)


def test_long_path_example_and_sufficient_budget():
    m = n = 3
    edges = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
    path = _path(m, n, edges, 0, 2)
    assert path == list(range(5))
    states = list(product(range(m), range(n)))
    b = max([2] + [len(_path(m, n, edges, *state)) + 1
                   for state in states if state not in edges])
    assert b == 6
    eta, sigma, delta, epsilon = .01, .1, .05, .5
    m_targets = len(states) - 1
    count = max(1, ceil(8 * sigma**2 * b**2 * log(2 * m_targets / delta)
                        / (epsilon - 2 * b * eta)**2))
    q = b * (eta + sigma * sqrt(2 * log(2 * m_targets / delta) / count))
    assert 2 * q <= epsilon


def test_conditional_regret_on_controlled_two_block_worlds():
    m, n = 2, 3
    states = list(product(range(m), range(n)))
    features = BlockFeatures((m, n)).matrix(states).astype(int)
    edges = [(0, 0), (1, 0), (1, 1), (1, 2)]
    positions = [states.index(edge) for edge in edges]
    weights = []
    for state in states:
        a = np.zeros(len(edges), dtype=int)
        if state != (0, 0):
            if state in edges:
                a[edges.index(state)] = 1
            else:
                for step, index in enumerate(_path(m, n, edges, *state)):
                    a[index] = 1 if step % 2 == 0 else -1
            a[0] -= 1
        weights.append(a)
    weights = np.array(weights)
    eta, sigma, delta, epsilon = .01, .1, .05, .5
    b = 4
    lam = sqrt(2 * log(2 * (len(states) - 1) / delta))
    count = max(1, ceil(8 * sigma**2 * b**2 * log(2 * (len(states) - 1) / delta)
                        / (epsilon - 2 * b * eta)**2))
    q = b * (eta + lam * sigma / sqrt(count))
    costs = np.array([0., .05, .08, .1, .11, .13])
    for theta in ([0., .1, .6, -.2], [0., -.2, .5, .3]):
        for residual_signs in product((-1., 1.), repeat=len(states)):
            values = features @ theta + eta * np.array(residual_signs)
            gains = values - values[0] - costs
            for noise_signs in product((-1., 1.), repeat=len(edges)):
                observations = values[positions] + np.array(noise_signs) * sigma / sqrt(count)
                lower = weights @ observations - costs - q
                lower[0] = 0.
                chosen = int(np.argmax(lower))
                assert gains[chosen] >= -1e-12
                assert np.max(gains) - gains[chosen] <= epsilon + 1e-12
