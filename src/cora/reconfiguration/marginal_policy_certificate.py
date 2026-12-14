"""Experimental marginal certificate for a fixed organizational proposal rule.

This module checks declared episode keys and numerical inputs only.  It does
not establish exchangeability, conditional return laws, physical support,
chronology, controller identity, or the absence of other development costs.
It never authorizes deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import math
from numbers import Integral, Real
import re

import numpy as np

from .fixed_bet_h3 import fixed_bet_paired_intervals


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f'{name} must be finite and in (0,1)')
    return float(value)


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _keys(values, name, *, allow_empty=False):
    keys = tuple(values)
    if (not allow_empty and not keys) or any(
        isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < 2**32 for k in keys
    ):
        raise ValueError(f'{name} must contain declared 32-bit episode keys')
    return tuple(map(int, keys))


@dataclass(frozen=True)
class ProposalObservation:
    """One fixed rule's proposal, before observing its independent reference.

    Keys denote episodes rather than organizations.  Decision keys can repeat
    when probes use common random numbers; each entry is charged as an
    organization episode.  For a nonbaseline proposal each reference key is
    used exactly once for each of the two supplied rows, baseline then target.
    """

    scene_id: str
    target: int
    baseline: int
    predicted_net_gain: float
    target_cost: float
    decision_keys: tuple[int, ...]
    reference_keys: tuple[int, ...] = ()
    paired_reference_returns: object = None


@dataclass(frozen=True)
class MarginalPolicyCalibration:
    policy_digest: str
    alpha_rank: float
    alpha_reference: float
    fixed_bet: float
    reference_horizon: int
    scene_ids: tuple[str, ...]
    calibration_keys: frozenset[int]
    rank: int
    threshold: float
    upper_scores: tuple[float, ...]
    decision_organization_episodes: int
    reference_organization_episodes: int
    adoption_authorized: bool = False


def _proposal_fields(row):
    if not isinstance(row, ProposalObservation) or not isinstance(row.scene_id, str) or not row.scene_id:
        raise ValueError('each proposal needs a nonempty scene id')
    for name in ('baseline', 'target'):
        value = getattr(row, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f'{name} must be a nonnegative organization index')
    prediction = _finite(row.predicted_net_gain, 'predicted net gain')
    cost = _finite(row.target_cost, 'target cost')
    if cost < 0 or (row.target == row.baseline and cost != 0):
        raise ValueError('cost must be nonnegative and zero at the status quo')
    return prediction, cost


def calibrate_marginal_policy(rows, *, policy_digest, alpha_rank, alpha_reference,
                              reference_horizon, fixed_bet=.99):
    """Calibrate the fixed rule's selected-gain overestimate on scene pairs.

    A nonbaseline row uses a fresh paired reference bank after the proposal.
    For that row, U = predicted net gain - reference lower net gain bounds
    S = predicted net gain - true net gain when the reference interval holds.
    A baseline proposal has true gain zero, so its score U=S=prediction and
    it requires no reference episodes.  Signed scores are retained.

    Under exchangeability of *complete* calibration and future scene, rule
    randomness, decision-bank, hypothetical reference-bank pairs, together
    with a prespecified rule, common reference horizon and bet, the returned
    kth score bounds the future S with marginal failure <= alpha_rank +
    alpha_reference.  Reference returns must lie in [0,1] and their paired
    differences must have the stated conditional-mean property even after
    observing the proposal. This is not a conditional per-scene guarantee.
    IDs and key checks do not prove any of those assumptions.
    """
    if not isinstance(policy_digest, str) or not _DIGEST.fullmatch(policy_digest):
        raise ValueError('a fixed rule SHA-256 digest is required')
    alpha_rank = _probability(alpha_rank, 'alpha_rank')
    alpha_reference = _probability(alpha_reference, 'alpha_reference')
    fixed_bet = _probability(fixed_bet, 'fixed_bet')
    if alpha_rank + alpha_reference >= 1:
        raise ValueError('total failure budget must be less than one')
    if isinstance(reference_horizon, bool) or not isinstance(reference_horizon, Integral) or reference_horizon < 1:
        raise ValueError('reference_horizon must be a positive integer')
    rows = tuple(rows)
    if not rows:
        raise ValueError('calibration scenes are required')
    scene_ids, all_keys, scores = [], set(), []
    decision_episodes = reference_episodes = 0
    for row in rows:
        prediction, cost = _proposal_fields(row)
        if row.scene_id in scene_ids:
            raise ValueError('calibration scene ids must be unique')
        scene_ids.append(row.scene_id)
        decision_keys = _keys(row.decision_keys, 'decision_keys', allow_empty=True)
        reference_keys = _keys(row.reference_keys, 'reference_keys', allow_empty=True)
        if set(decision_keys) & set(reference_keys):
            raise ValueError('decision and reference episode keys overlap')
        if (set(decision_keys) | set(reference_keys)) & all_keys:
            raise ValueError('episode keys overlap across calibration scenes')
        all_keys.update(decision_keys)
        all_keys.update(reference_keys)
        decision_episodes += len(decision_keys)
        if row.target == row.baseline:
            if reference_keys or row.paired_reference_returns is not None:
                raise ValueError('status quo needs no reference bank')
            scores.append(prediction)
            continue
        if len(reference_keys) != reference_horizon or len(set(reference_keys)) != len(reference_keys):
            raise ValueError('reference keys must be unique and match the fixed horizon')
        returns = np.asarray(row.paired_reference_returns, dtype=float)
        if returns.shape != (2, reference_horizon):
            raise ValueError('reference bank needs baseline and target rows at the fixed horizon')
        interval = fixed_bet_paired_intervals(returns, 0, alpha_reference, fixed_bet)
        if interval['empty'][0]:
            raise RuntimeError('empty paired reference interval')
        scores.append(prediction - (float(interval['lower'][0]) - cost))
        reference_episodes += 2 * reference_horizon
    if not np.isfinite(scores).all():
        raise ValueError('all calibration scores must be finite')
    rank = int((Decimal(len(rows)+1) * (Decimal(1)-Decimal(str(alpha_rank))))
               .to_integral_value(rounding=ROUND_CEILING))
    threshold = math.inf if rank > len(rows) else float(sorted(scores)[rank-1])
    return MarginalPolicyCalibration(policy_digest, alpha_rank, alpha_reference, fixed_bet,
                                     int(reference_horizon), tuple(scene_ids), frozenset(all_keys),
                                     rank, threshold, tuple(scores), decision_episodes,
                                     reference_episodes)


def apply_marginal_policy(calibration, proposal, *, policy_digest):
    """Propose the fixed rule's target only when its marginal lower bound > 0.

    The proposal must be produced from decision data before seeing a reference
    bank.  The counterfactual future reference in the proof is not collected.
    This function reports a numerical proposal, never a deployment permit.
    The status ``conditional_proposal`` refers to the assumptions, not a
    conditional probability guarantee given deployment or the calibration set.
    """
    if not isinstance(calibration, MarginalPolicyCalibration) or policy_digest != calibration.policy_digest:
        raise ValueError('the fixed proposal rule must match calibration')
    prediction, _ = _proposal_fields(proposal)
    keys = _keys(proposal.decision_keys, 'decision_keys', allow_empty=True)
    if proposal.scene_id in calibration.scene_ids or set(keys) & calibration.calibration_keys:
        raise ValueError('future decision must be separate from calibration')
    if proposal.reference_keys or proposal.paired_reference_returns is not None:
        raise ValueError('future reference data must not enter the decision')
    if proposal.target == proposal.baseline:
        return {'selected': proposal.baseline, 'lower_bound': 0.,
                'status': 'status_quo_proposed', 'adoption_authorized': False}
    if not math.isfinite(calibration.threshold):
        return {'selected': proposal.baseline, 'lower_bound': None,
                'status': 'abstain_vacuous', 'adoption_authorized': False}
    lower = prediction - calibration.threshold
    if not math.isfinite(lower):
        raise ValueError('numerical overflow in selected-gain lower bound')
    if lower <= 0:
        return {'selected': proposal.baseline, 'lower_bound': lower,
                'status': 'abstain', 'adoption_authorized': False}
    return {'selected': proposal.target, 'lower_bound': lower,
            'status': 'conditional_proposal', 'adoption_authorized': False}
