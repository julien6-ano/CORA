"""Finite-budget conservative linear bandit adapted to organization selection.

Inspired by conservative linear UCB (Kazerouni et al., NeurIPS 2017), but
this is not the published algorithm: the baseline is estimated, the cumulative
constraint is additive, test and decision pools can differ, and the final
recommendation uses a fixed-budget lower score. The diagnostic radii do not
constitute confidence intervals or inherit the paper's safety guarantee.
"""

from __future__ import annotations

import time

import numpy as np


def _positive_budgets(budgets):
    result = list(budgets)
    if not result or any(isinstance(b, (bool, np.bool_)) or not isinstance(b, (int, np.integer)) or b < 1 for b in result):
        raise ValueError('Budgets must contain positive integers')
    return [int(b) for b in result]


def _nonnegative(config, key, default, *, positive=False):
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError) as error:
        raise ValueError(f'{key} must be finite and {"positive" if positive else "nonnegative"}') from error
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f'{key} must be finite and {"positive" if positive else "nonnegative"}')
    return value


def run_conservative_linear(public, observe, budgets, seed, config):
    """Run independent fixed-budget procedures via the guarded observe callback.

    ``observe(index, step)`` returns a gross episode reward. Known reorganization
    costs are subtracted for both the conservative exploration rule and final
    net-gain score. The status quo is required in both public pools and used as
    a fallback. ``seed`` is accepted for the common runner interface; stable
    pool order breaks all ties deterministically.

    At step t the gate admits an experimental action if the diagnostic lower
    score for the *cumulative* net gain of the previously queried actions plus
    this action is at least ``-t * conservative_tolerance``. If none pass, it
    queries the status quo. This gate is a heuristic: regularized, fixed-radius
    intervals under adaptive sampling and model misspecification are not
    established by this routine. Outcomes are never labelled certified.
    """
    del seed
    budgets = _positive_budgets(budgets)
    ridge = _nonnegative(config, 'conservative_ridge', 1.0, positive=True)
    beta = _nonnegative(config, 'conservative_beta', 1.0)
    exploration = _nonnegative(config, 'conservative_exploration', 1.0)
    tolerance = _nonnegative(config, 'conservative_tolerance', 0.1)
    experiments, targets = public.pools(config)
    baseline = int(public.noop)
    if baseline not in experiments or baseline not in targets:
        raise ValueError('Status quo must be both testable and selectable')
    if float(public.costs[baseline]) != 0.0:
        raise ValueError('Status quo must have zero reorganization cost')
    x = np.asarray(public.features, dtype=float)
    costs = np.asarray(public.costs, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(costs) or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('Expected finite feature matrix with one row per organization')
    differences = x - x[baseline]
    decisions, logs = [], []
    stream = 0
    for budget in budgets:
        start = time.perf_counter()
        inverse = np.eye(x.shape[1], dtype=float) / ridge
        rhs = np.zeros(x.shape[1], dtype=float)
        cumulative_x = np.zeros(x.shape[1], dtype=float)
        cumulative_cost = 0.0
        queried, outcomes = [], []
        fallback_count = 0
        for step in range(budget):
            theta = inverse @ rhs
            candidate_sums = cumulative_x + differences[experiments]
            uncertainty = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', candidate_sums, inverse, candidate_sums), 0.0))
            cumulative_lower = candidate_sums @ theta - beta * uncertainty - cumulative_cost - costs[experiments]
            safe = cumulative_lower >= -(step + 1) * tolerance - 1e-12
            # The status quo is always available as a fallback, even if the
            # approximate cumulative score has become incompatible.
            if not np.any(safe):
                index = baseline
                fallback_count += 1
                admissible_count = 0
            else:
                candidates = experiments[safe]
                delta_x = differences[candidates]
                widths = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', delta_x, inverse, delta_x), 0.0))
                optimistic = delta_x @ theta + exploration * widths - costs[candidates]
                index = int(candidates[int(np.argmax(optimistic))])
                admissible_count = len(candidates)
            value = float(observe(index, stream))
            stream += 1
            if not np.isfinite(value):
                raise ValueError('Observation must be finite')
            row = x[index]
            transformed = inverse @ row
            inverse -= np.outer(transformed, transformed) / (1.0 + row @ transformed)
            inverse = (inverse + inverse.T) * 0.5
            rhs += row * value
            cumulative_x += differences[index]
            cumulative_cost += float(costs[index])
            queried.append(index)
            outcomes.append(value)
            logs.append({'step': step + 1, 'checkpoint': budget, 'index': index,
                         'outcome': value, 'phase': 'adaptive_conservative',
                         'intervention': public.bits[index].tolist(), 'admissible': True,
                         'cost': float(costs[index]), 'policy_version': public.policy_version,
                         'gate_eligible_count': int(admissible_count)})
        theta = inverse @ rhs
        target_x = differences[targets]
        widths = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', target_x, inverse, target_x), 0.0))
        lower = target_x @ theta - beta * widths - costs[targets]
        # Preserve status quo on a lower-score tie, independently of target order.
        baseline_pos = int(np.flatnonzero(targets == baseline)[0])
        best = np.max(lower)
        chosen_pos = baseline_pos if lower[baseline_pos] >= best - 1e-12 else int(np.argmax(lower))
        selected = int(targets[chosen_pos])
        decisions.append({'budget': budget, 'selected_index': selected, 'queries': len(queried),
                          'certified': False, 'predictions': (x @ theta).tolist(),
                          'parameters': theta.tolist(), 'rank': int(np.linalg.matrix_rank(x[queried])),
                          'experiment_cost': float(costs[queried].sum()),
                          'wall_seconds': time.perf_counter() - start,
                          'fallback_queries': fallback_count,
                          'checkpoint_protocol': 'independent fixed-budget procedure; no cross-checkpoint reuse',
                          'baseline_source': 'adapted conservative linear UCB; fixed-budget terminal recommendation',
                          'certificate_scope': 'diagnostic gate and lower scores only; no CLUCB safety or coverage guarantee',
                          'diagnostic_lower_scores': {int(i): float(v) for i, v in zip(targets, lower)},
                          'configuration': {'ridge': ridge, 'beta': beta, 'exploration': exploration,
                                            'tolerance': tolerance}})
    return decisions, logs
