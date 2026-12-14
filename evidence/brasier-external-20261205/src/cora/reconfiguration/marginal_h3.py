"""Finite-catalogue H3 score bounds and scene-level split calibration.

This module does not claim per-scene deterministic H3. A finite marginal
guarantee requires exchangeable calibration and future scenes, simultaneous
reference accuracy, and the same catalogue/features across scenes.
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linprog


def minimax_residual_bounds(features, mean, radii):
    """Bounds on min_beta max_i |mu_i - (X beta)_i| given |mu-y|<=r.

    The lower program optimizes over all possible true vectors in the box;
    the upper program minimizes the worst residual over that box. These are
    valid conditional on simultaneous box coverage, up to numerical LP error.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(mean, dtype=float)
    r = np.asarray(radii, dtype=float)
    if x.ndim != 2 or not x.size or y.shape != (len(x),) or r.shape != y.shape:
        raise ValueError('Mismatched or empty inputs')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError('Inputs must be finite and radii nonnegative')
    n, p = x.shape
    A = np.vstack((np.c_[x, -np.ones(n)], np.c_[-x, -np.ones(n)]))
    c = np.r_[np.zeros(p), 1.]
    bounds = [(None,None)]*p + [(0,None)]
    lower = linprog(c, A_ub=A, b_ub=np.r_[y+r, -y+r], bounds=bounds, method='highs')
    upper = linprog(c, A_ub=A, b_ub=np.r_[y-r, -y-r], bounds=bounds, method='highs')
    point = linprog(c, A_ub=A, b_ub=np.r_[y, -y], bounds=bounds, method='highs')
    if not all(z.success and np.isfinite(z.fun) for z in (lower, point, upper)):
        raise RuntimeError('Minimax LP failed')
    # Compute an upper value using the actual beta and add tolerance; numerical
    # margins are not formal-arithmetic certificates.
    scale = 1. + np.max(np.abs(y)) + np.max(r)
    tol = 1e-8 * scale
    l = max(0., float(lower.fun)-tol)
    u = float(np.max(np.abs(y - x@upper.x[:p]) + r)) + tol
    return {'lower': l, 'upper': u, 'point': max(0., float(point.fun)),
            'numerical_tolerance': float(tol)}


@dataclass(frozen=True)
class SceneCalibration:
    alpha_conformal: float
    n: int
    rank: int
    threshold: float
    calibration_ids: tuple[str, ...]


def calibrate_scene_scores(ids: Sequence[str], upper_scores: Sequence[float], alpha: float) -> SceneCalibration:
    """Conservative conformal quantile of scene-level upper score bounds.

    The n scores must use calibration scenes only. For insufficient n the
    threshold is +infinity, giving a vacuous guarantee instead of inventing
    an unattainable finite quantile.
    """
    ids = tuple(ids)
    a = np.asarray(upper_scores, dtype=float)
    if len(ids) == 0 or len(set(ids)) != len(ids) or any(not isinstance(i,str) or not i for i in ids):
        raise ValueError('Unique nonempty calibration scene identifiers required')
    if a.shape != (len(ids),) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Finite nonnegative upper score per scene required')
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    # Interpret the supplied decimal probability exactly, avoiding floating
    # roundoff accidentally choosing too small an order statistic.
    rank = int((Decimal(len(ids)+1)*(Decimal(1)-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    threshold = math.inf if rank > len(ids) else float(np.sort(a)[rank-1])
    return SceneCalibration(float(alpha), len(ids), rank, threshold, ids)


def classify_test_score(calibration: SceneCalibration, scene_id: str, bounds: dict) -> str:
    if scene_id in calibration.calibration_ids:
        raise ValueError('Calibration and test scenes must be distinct')
    l, u = bounds['lower'], bounds['upper']
    if not np.isfinite(l) or not np.isfinite(u) or not 0 <= l <= u:
        raise ValueError('Invalid test score bounds')
    if u <= calibration.threshold:
        return 'covered'
    if l > calibration.threshold:
        return 'violation'
    return 'uncertain'
