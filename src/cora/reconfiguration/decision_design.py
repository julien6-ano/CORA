"""Pilot-trained, fixed-budget organization-probe designs.

The decision-oriented plan greedily minimizes a pilot-weighted linear-design
variance surrogate; it is not an LP certificate and is not claimed to minimize
regret. Plans are frozen before observations on the assessment scene. Only
pilot returns at experimentally accessible organizations may be supplied.
"""
from __future__ import annotations

import numpy as np


def rank_first(features, accessible, baseline, count):
    x = np.asarray(features, dtype=float)
    a = sorted(accessible)
    if baseline not in a or count < 1 or count > len(a):
        raise ValueError('Baseline and a feasible number of accessible probes required')
    chosen = [baseline]
    rank = np.linalg.matrix_rank(x[chosen])
    for i in a:
        if i == baseline:
            continue
        candidate_rank = np.linalg.matrix_rank(x[chosen + [i]])
        if candidate_rank > rank:
            chosen.append(i)
            rank = candidate_rank
    chosen.extend(i for i in a if i not in chosen)
    return chosen[:count]


def plans_from_pilot(features, accessible, targets, costs, baseline, pilot_returns,
                     *, budget, rank_probes, wide_probes, deterministic,
                     ridge=0.1, probe_batch=1, unique_decision=False):
    """Produce three allocations from independent development data and public geometry.

    ``pilot_returns`` has one row per independent pilot scene and one column per
    *accessible* organization in the supplied order. No assessment values or
    samples are accepted. Target weights are the pilot-average softmax of
    predicted net gains using least squares on accessible pilot means. The
    score is the weighted sum of regularized contrast variances; the ridge is
    an optimization device and does not enter the final certificates.

    ``rank_repeat`` distributes pulls over the rank-first prefix;
    ``breadth`` distributes them over a wider rank-first prefix; ``decision``
    greedily minimizes the surrogate after each pull. With deterministic=True,
    unique decision probes are enforced: repeated same-scene rollouts provide
    no statistical information, although rank_repeat still spends its stated
    logical budget. Every method receives exactly ``budget`` pulls.
    """
    x = np.asarray(features, dtype=float)
    a = np.asarray(accessible)
    t = np.asarray(targets)
    c = np.asarray(costs, dtype=float)
    y = np.asarray(pilot_returns, dtype=float)
    if (x.ndim != 2 or not x.size or not np.isfinite(x).all()
        or a.ndim != 1 or t.ndim != 1 or len(a) < 1 or len(t) < 1
        or not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(t.dtype, np.integer)
        or len(set(a.tolist())) != len(a) or len(set(t.tolist())) != len(t)
        or np.any(a < 0) or np.any(a >= len(x)) or np.any(t < 0) or np.any(t >= len(x))
        or baseline not in a or baseline not in t
        or c.shape != (len(x),) or np.any(np.isnan(c)) or np.any(c < 0)
        or c[baseline] != 0 or not np.isfinite(c[t]).all()
        or y.ndim != 2 or y.shape[1] != len(a) or y.shape[0] < 1 or not np.isfinite(y).all()
        or type(budget) is not int or budget < 1
        or type(rank_probes) is not int or type(wide_probes) is not int
        or not 1 <= rank_probes <= wide_probes <= min(len(a), budget)
        or not isinstance(deterministic, (bool, np.bool_))
        or type(probe_batch) is not int or probe_batch < 1 or budget % probe_batch != 0
        or not isinstance(unique_decision, (bool, np.bool_))
        or (deterministic or unique_decision) and budget // probe_batch > len(a)
        or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError('Invalid public catalogue, pilot values, or equal-budget design inputs')
    # Fit only accessible pilot entries. The fitted values of inaccessible
    # targets are predictions, not hidden measurements.
    theta = np.linalg.lstsq(x[a], y.T, rcond=1e-12)[0]
    predicted = (x[t] @ theta).T
    baseline_pos = int(np.flatnonzero(t == baseline)[0])
    net = predicted - predicted[:, baseline_pos, None] - c[t]
    scale = max(float(np.std(net)), 1e-8)
    logits = net / scale
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    weights = weights.mean(axis=0)
    delta_x = x[t] - x[baseline]

    def allocate_even(indices):
        counts = np.zeros(len(x), dtype=int)
        for j in range(budget):
            counts[indices[j % len(indices)]] += 1
        return counts

    rank_plan = allocate_even(rank_first(x, a.tolist(), baseline, rank_probes))
    wide_plan = allocate_even(rank_first(x, a.tolist(), baseline, wide_probes))
    counts = np.zeros(len(x), dtype=int)
    counts[baseline] = probe_batch
    inverse = np.linalg.inv(ridge * np.eye(x.shape[1]) + probe_batch * np.outer(x[baseline], x[baseline]))
    for _ in range(budget // probe_batch - 1):
        # Rank-one inverse update; deterministic ties favor the smallest index.
        options = []
        for index in sorted(a.tolist()):
            if (deterministic or unique_decision) and counts[index] > 0:
                continue
            u = inverse @ x[index]
            decrease = probe_batch * np.dot(weights, (delta_x @ u) ** 2) / (1.0 + probe_batch * (x[index] @ u))
            options.append((float(decrease), -int(index), u))
        if not options:
            raise ValueError('Insufficient accessible unique probes')
        _, negative_index, u = max(options, key=lambda item: (item[0], item[1]))
        index = -negative_index
        inverse -= probe_batch * np.outer(u, u) / (1.0 + probe_batch * (x[index] @ u))
        counts[index] += probe_batch
    return {'rank_repeat': rank_plan.tolist(), 'breadth': wide_plan.tolist(),
            'decision': counts.tolist(), 'target_weights': weights.tolist(),
            'targets': t.tolist(), 'pilot_scenes': y.shape[0], 'ridge': float(ridge),
            'probe_batch': probe_batch, 'unique_decision': bool(unique_decision),
            'score': 'pilot-weighted regularized linear contrast variance; surrogate only',
            'information_rule': 'all plans fixed using separate pilots before assessment data',
            'equal_budget': budget}
