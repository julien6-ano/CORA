"""Paired scene-level comparisons with explicitly bounded reference error.

Reference intervals must cover all inputs jointly at the probability declared
by the caller. Bootstrap intervals are approximate population summaries, not
finite-sample guarantees and not evidence of equivalence when degenerate.
"""
from __future__ import annotations

import numpy as np


def _catalog(lower, upper, costs, selected, comparator):
    lo, hi, cost = (np.asarray(x, dtype=float) for x in (lower, upper, costs))
    if lo.ndim != 2 or not lo.size or hi.shape != lo.shape or cost.shape != lo.shape:
        raise ValueError("Reference and cost arrays must share a nonempty scene by catalog shape")
    if not all(np.isfinite(x).all() for x in (lo, hi, cost)) or np.any(lo > hi) or np.any(cost < 0):
        raise ValueError("Reference bounds and nonnegative costs must be finite and ordered")
    indices = []
    for data in (selected, comparator):
        x = np.asarray(data)
        if x.shape != (lo.shape[0],) or not np.issubdtype(x.dtype, np.integer):
            raise ValueError("One integer catalog index per scene is required")
        if np.any(x < 0) or np.any(x >= lo.shape[1]):
            raise ValueError("Selection is outside the catalog")
        indices.append(x)
    return lo, hi, cost, *indices


def paired_regret_bounds(lower, upper, costs, selected, comparator):
    """Per-scene interval for regret(selected) minus regret(comparator).

    The common exhaustive-oracle term cancels, even when its estimate is
    noisy. All methods must use the same underlying catalog and costs.
    """
    lo, hi, cost, sel, cmp = _catalog(lower, upper, costs, selected, comparator)
    i = np.arange(len(sel))
    fixed_cost = cost[i, sel] - cost[i, cmp]
    low = lo[i, cmp] - hi[i, sel] + fixed_cost
    high = hi[i, cmp] - lo[i, sel] + fixed_cost
    low[sel == cmp] = 0.0
    high[sel == cmp] = 0.0
    return low, high


def gain_bounds(lower, upper, costs, selected, status_quo):
    """Bounds for each selected net gain relative to its own status quo."""
    lo, hi = paired_regret_bounds(lower, upper, costs, selected, status_quo)
    return -hi, -lo


def paired_scene_bootstrap(lower, upper, *, family_size, seed, repetitions=10000,
                           alpha_scene=0.04, alpha_reference=0.01):
    """Bootstrap interval for mean paired effect with reference uncertainty.

    ``alpha_reference`` is an external budget for *simultaneous* reference
    intervals across the declared family; this function cannot establish it.
    Bonferroni applies to the bootstrap portion. Resampling scenes rather than
    episodes captures between-scene variability. Results are approximate and
    assume independent scene units and an appropriate percentile bootstrap.
    """
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lo.ndim != 1 or not len(lo) or hi.shape != lo.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
        raise ValueError("Finite ordered scene intervals required")
    if type(family_size) is not int or family_size < 1:
        raise ValueError("A positive, prespecified family size is required")
    if type(repetitions) is not int or repetitions < 1000 or type(seed) is not int or seed < 0:
        raise ValueError("Use at least 1000 repetitions and a nonnegative integer seed")
    if not 0 < alpha_scene < 1 or not 0 <= alpha_reference < 1 or alpha_scene + alpha_reference >= 1:
        raise ValueError("Invalid error budgets")
    result = {"n": len(lo), "mean_bounds": [float(lo.mean()), float(hi.mean())],
              "family_size": family_size, "alpha_scene": float(alpha_scene),
              "alpha_reference_external": float(alpha_reference),
              "scene_bootstrap_interval": None, "interval_status": None}
    if len(lo) < 20:
        result["interval_status"] = "insufficient_scenes"
        return result
    if np.ptp(lo) == 0 and np.ptp(hi) == 0:
        result["interval_status"] = "degenerate_empirical_distribution"
        return result
    rng = np.random.default_rng(seed)
    lows, highs = np.empty(repetitions), np.empty(repetitions)
    for start in range(0, repetitions, 512):
        end = min(start + 512, repetitions)
        draw = rng.integers(0, len(lo), size=(end-start, len(lo)))
        lows[start:end] = lo[draw].mean(axis=1)
        highs[start:end] = hi[draw].mean(axis=1)
    tail = alpha_scene / (2 * family_size)
    result["scene_bootstrap_interval"] = [float(np.quantile(lows, tail)), float(np.quantile(highs, 1-tail))]
    result["interval_status"] = "computed_approximate"
    return result
