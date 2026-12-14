"""Diagnostic calibration of additive model error on a paired binary star.

Rows are ordered 00, 10, 01, 11; each column contains a paired episode.
This module does not establish support, independence, exchangeability, source
provenance or numerical correctness, and never authorizes deployment.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def _probability(value, name):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(value) or not 0 < float(value) < 1):
        raise ValueError(f"{name} must be a finite probability in (0,1)")
    return float(value)


def _support(bounds):
    try:
        b = np.asarray(bounds, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("a finite, nondegenerate common support is required") from exc
    if b.shape != (2,) or not np.isfinite(b).all() or b[0] >= b[1]:
        raise ValueError("a finite, nondegenerate common support is required")
    lo, hi = map(float, b)
    width = hi - lo
    if not math.isfinite(width) or width <= 0:
        raise ValueError("support width must be finite and positive")
    return lo, hi, width


def paired_star_score_bounds(returns, *, support, delta, method="bernstein"):
    """Bound the minimax additive residual of one paired 2x2 catalogue.

    The four row means are ordered 00, 10, 01, 11. Their exact minimax
    L-infinity additive residual is |mu11-mu10-mu01+mu00|/4. The returns
    must share a *known* support and each column must be an iid draw of the
    whole four-return vector conditional on the scene. Organization returns
    within a column may be arbitrarily dependent. ``delta`` is the two-sided
    failure budget for this contrast. In the Bernstein case we use the
    empirical-Bernstein fixed-sample inequality for bounded iid observations;
    neither the method nor sample size may be selected using these returns.

    The upper bound is also capped by half the support width: a constant
    additive model at the support midpoint has residual at most that value.
    Floating-point arithmetic is not certified, including the cap. The
    returned interval is diagnostic and relies on all stated assumptions.
    """
    lower_support, upper_support, width = _support(support)
    delta = _probability(delta, "delta")
    x = np.asarray(returns, dtype=float)
    if (x.ndim != 2 or x.shape[0] != 4 or x.shape[1] < 2
            or not np.isfinite(x).all()
            or np.any(x < lower_support) or np.any(x > upper_support)):
        raise ValueError("four finite paired return rows inside support, with at least two columns, are required")
    if method not in ("bernstein", "hoeffding"):
        raise ValueError("method must be bernstein or hoeffding")
    # Scaling the bounded returns before forming a contrast avoids overflow in
    # summation. The normalized contrast has range [-2, 2], of width four.
    scaled = (x - lower_support) / width
    z = (scaled[3] - scaled[1]) - (scaled[2] - scaled[0])
    n = x.shape[1]
    mean = float(np.mean(z))
    sample_var = float(np.var(z, ddof=1))
    if method == "bernstein":
        log_term = math.log(4.) - math.log(delta)
        radius = math.sqrt(2 * sample_var * log_term / n) + 28 * log_term / (3 * (n - 1))
    else:
        log_term = math.log(2.) - math.log(delta)
        radius = 2 * math.sqrt(2 * log_term / n)
    score_estimate = width * abs(mean) / 4
    score_lower = width * max(0., abs(mean) - radius) / 4
    score_upper = width * min(2., abs(mean) + radius) / 4
    contrast_mean, contrast_radius = width * mean, width * radius
    if not np.isfinite([score_estimate, score_lower, score_upper, contrast_mean, contrast_radius]).all():
        raise ValueError("numerical overflow while calculating score bounds")
    return {
        "episodes": int(n), "method": method, "delta": delta,
        "support": [lower_support, upper_support],
        "estimated_score": score_estimate, "lower": score_lower, "upper": score_upper,
        "contrast_mean": contrast_mean, "contrast_radius": contrast_radius,
        "support_only_upper": width / 2,
        "formal_arithmetic_verified": False, "physical_assumptions_verified": False,
        "adoption_authorized": False,
        "scope": "fixed-sample iid paired contrast under the stated common support; numerical diagnostic",
    }


def calibrate_star_h3(returns_by_scene, *, support, alpha_reference, alpha_conformal,
                      scene_ids, evaluation_ids, method="bernstein"):
    """Calibrate a marginal H3 score bound on disjoint scene identifiers.

    Allocate alpha_reference equally among the m calibration reference banks.
    Their simultaneous score-upper-bound event then holds by a union bound;
    independence between scenes is not needed for this part. Under
    exchangeability of the m true scene scores and a future true score, the
    conformal order statistic covers the future score with probability at least
    1-alpha_reference-alpha_conformal, subject to all episode and support
    assumptions and numerical accuracy. The statement is marginal over scenes,
    not conditional on each scene or calibration set. Identifiers cannot prove
    statistical independence, non-leakage, exchangeability or provenance.
    """
    _, _, width = _support(support)
    alpha_reference = _probability(alpha_reference, "alpha_reference")
    alpha_conformal = _probability(alpha_conformal, "alpha_conformal")
    if alpha_reference + alpha_conformal >= 1:
        raise ValueError("failure budgets must sum to less than one")
    if isinstance(scene_ids, (str, bytes)) or isinstance(evaluation_ids, (str, bytes)):
        raise ValueError("scene identifiers must be sequences, not strings")
    try:
        ids = tuple(scene_ids)
        eval_ids = tuple(evaluation_ids)
        banks = tuple(returns_by_scene)
    except TypeError as exc:
        raise ValueError("scene identifiers and banks must be sequences") from exc
    for names in (ids, eval_ids):
        if (not names or any(not isinstance(item, str) or not item for item in names)
                or len(set(names)) != len(names)):
            raise ValueError("unique nonempty scene identifiers required")
    if set(ids) & set(eval_ids):
        raise ValueError("calibration and evaluation scene identifiers must be disjoint")
    if len(ids) != len(banks):
        raise ValueError("one bank per calibration scene required")
    per_scene = alpha_reference / len(ids)
    if not 0 < per_scene < 1:
        raise ValueError("per-scene reference failure budget underflowed")
    scores = [paired_star_score_bounds(bank, support=support, delta=per_scene, method=method)
              for bank in banks]
    # Compute the order statistic rank exactly from the submitted binary64
    # failure probability, to avoid accidentally rounding a rank down.
    n = len(ids)
    raw_rank = (n + 1) * (1 - Fraction.from_float(alpha_conformal))
    rank = -(-raw_rank.numerator // raw_rank.denominator)
    if rank <= n:
        eta = sorted(item["upper"] for item in scores)[rank - 1]
        status = "finite_rank"
    else:
        eta = None
        status = "vacuous_rank"
    return {
        "status": status, "scenes": n, "rank": rank, "eta": eta,
        "scores": scores, "calibration_scene_ids": list(ids),
        "evaluation_scene_ids": list(eval_ids), "method": method,
        "alpha_reference": alpha_reference, "alpha_conformal": alpha_conformal,
        "per_scene_reference_delta": per_scene, "support_only_upper": width / 2,
        "formal_arithmetic_verified": False, "physical_assumptions_verified": False,
        "adoption_authorized": False,
        "scope": "marginal across exchangeable scenes, conditional on paired episode and support assumptions; diagnostic",
    }
