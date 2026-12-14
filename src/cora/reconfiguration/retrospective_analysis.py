"""Post-hoc paired comparison of fixed CORA decisions and new selectors.

Reference bounds are inputs, not inferred certificates. The caller must
allocate a simultaneous reference error budget across the complete family.
Scene bootstrap intervals describe variability across independent scenes;
they do not turn an already observed cohort into a prospective experiment.
"""
from __future__ import annotations

import numpy as np

from cora.reconfiguration.confirmatory_analysis import (
    gain_bounds,
    paired_regret_bounds,
    paired_scene_bootstrap,
)


def summarize_comparison(
    reference_means, reference_lower, reference_upper, costs, targets,
    cora_choices, baseline_choices, status_quo, *, family_size, seed,
    repetitions=10000, alpha_scene=0.04, alpha_reference=0.01,
):
    """Summarize one matched cohort using held-out reference intervals.

    Arrays have one row per independent scene and one column per organization.
    ``targets`` is a boolean mask: both choices and the status quo must be
    admissible targets. Regrets based on reference means are descriptive;
    the paired effect interval includes the supplied reference bounds.
    """
    mean = np.asarray(reference_means, dtype=float)
    lo = np.asarray(reference_lower, dtype=float)
    hi = np.asarray(reference_upper, dtype=float)
    cost = np.asarray(costs, dtype=float)
    mask = np.asarray(targets)
    if mean.ndim != 2 or not mean.size or any(x.shape != mean.shape for x in (lo, hi, cost, mask)):
        raise ValueError("Reference, cost, and target arrays must share a nonempty scene-by-catalog shape")
    if mask.dtype != np.bool_:
        raise ValueError("Targets must be a boolean mask")
    if not np.isfinite(mean).all() or np.any(mean < lo) or np.any(mean > hi):
        raise ValueError("Reference means must be finite and lie within their bounds")
    selections = []
    for raw in (cora_choices, baseline_choices, status_quo):
        choices = np.asarray(raw)
        if choices.shape != (len(mean),) or not np.issubdtype(choices.dtype, np.integer):
            raise ValueError("Each scene needs one integer choice per method")
        if np.any(choices < 0) or np.any(choices >= mean.shape[1]):
            raise ValueError("Choice outside the catalog")
        if not mask[np.arange(len(mean)), choices].all():
            raise ValueError("Choice outside the deployment targets")
        selections.append(choices)
    cora, baseline, status = selections
    lower, upper = paired_regret_bounds(lo, hi, cost, cora, baseline)
    interval = paired_scene_bootstrap(
        lower, upper, family_size=family_size, seed=seed, repetitions=repetitions,
        alpha_scene=alpha_scene, alpha_reference=alpha_reference,
    )
    net = mean - cost
    rows = np.arange(len(mean))
    oracle = np.max(np.where(mask, net, -np.inf), axis=1)
    cora_regret = oracle - net[rows, cora]
    baseline_regret = oracle - net[rows, baseline]
    result = {
        "scope": "post-hoc comparison; reference validity and bootstrap assumptions are external",
        "n": len(mean),
        "mean_cora_regret_reference_estimate": float(cora_regret.mean()),
        "mean_baseline_regret_reference_estimate": float(baseline_regret.mean()),
        "mean_cora_minus_baseline_regret_reference_estimate": float((cora_regret - baseline_regret).mean()),
        "paired_interval": interval,
        "methods": {},
    }
    for name, choices in (("cora", cora), ("baseline", baseline)):
        gain_lo, gain_hi = gain_bounds(lo, hi, cost, choices, status)
        gain = net[rows, choices] - net[rows, status]
        result["methods"][name] = {
            "mean_gain_reference_estimate": float(gain.mean()),
            "status_quo_count": int(np.count_nonzero(choices == status)),
            "negative_gain_reference_estimate_count": int(np.count_nonzero(gain < 0)),
            "negative_gain_reference_interval_count": int(np.count_nonzero(gain_hi < 0)),
            "gain_sign_uncertain_count": int(np.count_nonzero((gain_lo < 0) & (gain_hi >= 0))),
        }
    return result
