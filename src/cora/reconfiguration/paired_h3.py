"""Conservative scene-level H3 calibration from paired outcome differences.

Each return is in [0, 1], each column is one iid episode stream conditional
on the scene, and all catalogue organizations in a column use that stream.
Calibration is only marginal across exchangeable scenes, never a deterministic
per-scene certificate. Bounds use numerical linear programming and are subject
to solver tolerances. An identifier check cannot prove data independence.
"""
from __future__ import annotations

import numpy as np

from .marginal_h3 import calibrate_scene_scores, minimax_residual_bounds
from .paired_concentration import paired_intervals


def paired_minimax_residual_bounds(features, returns, baseline, delta, method="bernstein"):
    """Bound the usual minimum L-infinity model discrepancy for one scene.

    The model must contain an intercept. ``returns`` has one row per catalogue
    organization, in feature order, and at least two paired episode columns.
    Simultaneous fixed-sample confidence intervals for mean differences to the
    specified baseline are first constructed, then propagated through a
    minimax LP. The difference box may include impossible joint values; this
    can only widen the result. Delta is the total failure budget over all
    catalogue differences in this scene, not an individual-contrast budget.
    Method ``predictable`` uses fixed-horizon predictable intervals, whose
    centers are weighted and whose final intersections may be asymmetric. The
    method and horizon must be fixed in advance; any data-dependent comparison
    across methods or horizons requires an additional error allocation.
    """
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("features must be a finite matrix with at least two rows")
    z = np.asarray(returns, dtype=float)
    if z.ndim != 2 or z.shape[0] != len(x):
        raise ValueError("returns must have one row per feature row")
    if isinstance(baseline, (bool, np.bool_)):
        raise ValueError("invalid baseline")
    if isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (int, float, np.number)) or not np.isfinite(delta):
        raise ValueError("delta must be a finite probability")
    # The uncentered H3 score equals the centered score with an added
    # intercept only if the original model contains a constant vector.
    coefficients, _, _, _ = np.linalg.lstsq(x, np.ones(len(x)), rcond=None)
    if not np.allclose(x @ coefficients, 1., rtol=0., atol=1e-10):
        raise ValueError("feature model must contain an intercept")
    if method == "predictable":
        # Load the optional dependency only for this method so historical
        # Hoeffding/Bernstein source snapshots remain self-contained.
        from .predictable_paired_confidence import predictable_paired_intervals
        contrasts = predictable_paired_intervals(z, baseline=baseline, delta=float(delta))
        if np.any(contrasts["empty"]):
            raise RuntimeError("Empty predictable contrast interval")
    else:
        contrasts = paired_intervals(z, baseline=baseline, delta=float(delta), method=method)
    centered_features = np.column_stack((x - x[baseline], np.ones(len(x))))
    midpoint = np.zeros(len(x))
    radius = np.zeros(len(x))
    idx = contrasts["indices"]
    midpoint[idx] = (contrasts["lower"] + contrasts["upper"]) / 2
    radius[idx] = (contrasts["upper"] - contrasts["lower"]) / 2
    result = minimax_residual_bounds(centered_features, midpoint, radius)
    # Regardless of correlations, means lie in [0,1]; the constant 1/2 is a
    # feasible model because an intercept is available. Preserve a numerical
    # margin because the intercept test and LP use floating-point arithmetic.
    result["upper"] = min(result["upper"], .5 + result["numerical_tolerance"])
    return {**result, "baseline": int(baseline), "delta": float(delta),
            "method": method, "episodes": int(z.shape[1]),
            "contrast_indices": idx.tolist(),
            "contrast_lower": contrasts["lower"].tolist(),
            "contrast_upper": contrasts["upper"].tolist(),
            "formal_arithmetic_verified": False}


def calibrate_paired_scene_scores(features, scene_ids, returns_by_scene, evaluation_scene_ids,
                                  baseline=0, alpha_reference=.01,
                                  alpha_conformal=.04, method="bernstein"):
    """Calibrate H3 using disjoint scene identifiers and paired catalogues.

    All calibration scenes must be independent of the evaluation scenes;
    their true H3 scores and future scores must be exchangeable. For n
    calibration scenes, each paired reference gets alpha_reference / n, so a
    union bound gives simultaneous reference coverage >= 1-alpha_reference.
    The conformal order statistic then covers a future true score marginally
    with probability >= 1-alpha_reference-alpha_conformal, up to numerical
    error, without assuming independent organization returns within an episode.
    Names alone cannot establish independence or prevent data leakage.
    """
    ids, eval_ids, banks = tuple(scene_ids), tuple(evaluation_scene_ids), tuple(returns_by_scene)
    for names in (ids, eval_ids):
        if not names or any(not isinstance(i, str) or not i for i in names) or len(set(names)) != len(names):
            raise ValueError("unique nonempty scene identifiers required")
    if set(ids) & set(eval_ids):
        raise ValueError("calibration and evaluation scenes must be disjoint")
    if len(banks) != len(ids):
        raise ValueError("one paired return bank per calibration scene required")
    if isinstance(alpha_reference, (bool, np.bool_)) or not isinstance(alpha_reference, (int, float, np.number)) or not 0 < float(alpha_reference) < 1:
        raise ValueError("alpha_reference must be in (0,1)")
    if isinstance(alpha_conformal, (bool, np.bool_)) or not isinstance(alpha_conformal, (int, float, np.number)) or not 0 < float(alpha_conformal) < 1:
        raise ValueError("alpha_conformal must be in (0,1)")
    if float(alpha_reference) + float(alpha_conformal) >= 1:
        raise ValueError("failure budgets must sum to less than one")
    delta = float(alpha_reference) / len(ids)
    scores = tuple(paired_minimax_residual_bounds(features, bank, baseline, delta, method) for bank in banks)
    calibration = calibrate_scene_scores(ids, [s["upper"] for s in scores], float(alpha_conformal))
    return {"calibration": calibration, "scores": scores, "evaluation_scene_ids": eval_ids,
            "alpha_reference": float(alpha_reference), "alpha_conformal": float(alpha_conformal),
            "per_scene_reference_delta": delta, "method": method,
            "guarantee_scope": "marginal across exchangeable scenes; conditional on stated episode assumptions and numerical accuracy"}
