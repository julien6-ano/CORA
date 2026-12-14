"""Marginal calibration of a latent score using noisy upper scores.

This procedure does not provide simultaneous coverage of calibration scores.
It requires exchangeability of complete scene/reference-bank pairs, and a
prespecified reference-bank procedure that upper-bounds the future latent
score with failure probability at most ``alpha_reference``. The future bank
is a mathematical coupling and need not be observed by a decision maker.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .marginal_h3 import SceneCalibration, calibrate_scene_scores


@dataclass(frozen=True)
class NoisyScoreCalibration:
    calibration: SceneCalibration
    alpha_reference: float
    marginal_failure_bound: float


def calibrate_noisy_upper_scores(ids, upper_scores, alpha_rank, alpha_reference):
    """Calibrate scores computed by one fixed procedure on exchangeable banks.

    If U is the upper score computed on a hypothetical future bank and S is
    its latent score, P(S > U) <= alpha_reference. Rank validity gives
    P(U > threshold) <= alpha_rank. Their union bounds P(S > threshold).
    The reference error is per *future scene*, not per calibration scene.
    This statement is marginal, and does not permit post-hoc method selection.
    """
    if isinstance(alpha_reference, bool):
        raise ValueError('alpha_reference must be finite and in (0,1)')
    try:
        delta = float(alpha_reference)
    except (TypeError, ValueError) as exc:
        raise ValueError('alpha_reference must be finite and in (0,1)') from exc
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('alpha_reference must be finite and in (0,1)')
    result = calibrate_scene_scores(ids, upper_scores, alpha_rank)
    if result.alpha_conformal + delta >= 1:
        raise ValueError('total failure budget must be less than one')
    return NoisyScoreCalibration(result, delta, result.alpha_conformal + delta)
