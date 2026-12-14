"""One-sided reference bounds for the exploratory marginal policy certificate.

This is a numerical research prototype. It does not check the proposal rule's
identity, reachability, physical support, costs or exchangeability. It never
authorizes deployment. Its risk statement is marginal, including abstentions.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import math
from numbers import Integral, Real

from .marginal_policy_certificate import (
    MarginalPolicyCalibration,
    apply_marginal_policy,
    calibrate_marginal_policy,
)


@dataclass(frozen=True)
class OneSidedPolicyCalibration:
    """Record both the one-sided error budget and the reused interval budget."""

    underlying: MarginalPolicyCalibration
    alpha_reference_one_sided: float
    alpha_reference_two_sided: float
    rank_failure_exact: str
    marginal_failure_exact: str
    marginal_failure_bound: float
    adoption_authorized: bool = False


@dataclass(frozen=True)
class OneSidedPolicyState:
    """A failed calibration remains explicitly unusable, with no deploy right."""

    calibration: OneSidedPolicyCalibration | None
    error_type: str | None
    adoption_authorized: bool = False


def _outward_float(value):
    """Round a nonnegative rational upward when its nearest float is smaller."""
    result = float(value)
    if Fraction.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def allocate_fixed_rank_risk(n, rank, total_risk):
    """Allocate reference risk after fixing rank and total risk before data.

    For rank ``k`` among ``n`` calibration scores, exchangeability bounds the
    marginal rank error by exactly ``(n+1-k)/(n+1)`` (or less with ties). The
    rest of the user-declared decimal risk is assigned to the lower reference
    endpoint. The returned floating-point beta is rounded down when necessary.
    This function does not choose a rank or bet from observations. A finite
    threshold requires ``1 <= rank <= n``. The conservative delegated
    two-sided routine imposes ``alpha_rank + 2*beta < 1``.
    """
    if (isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 1_000_000
            or isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= n):
        raise ValueError('n and a finite fixed rank must be positive integers')
    if (isinstance(total_risk, bool) or not isinstance(total_risk, Real)
            or not math.isfinite(total_risk) or not 0 < total_risk < 1):
        raise ValueError('total risk must be finite and in (0,1)')
    n, rank = int(n), int(rank)
    rank_risk = Fraction(n + 1 - rank, n + 1)
    target = Fraction(str(total_risk))
    remaining = target - rank_risk
    if remaining <= 0 or remaining >= Fraction(1, 2):
        raise ValueError('the fixed rank leaves no supported reference risk')
    beta = float(remaining)
    if Fraction.from_float(beta) > remaining:
        beta = math.nextafter(beta, 0.)
    if beta <= 0:
        raise ValueError('reference risk underflows floating point')
    # Any alpha in [rank_risk, rank_risk+1/(n+1)) gives this rank.
    alpha_rank = float(rank_risk + Fraction(1, 2 * (n + 1)))
    computed_rank = int((Decimal(n + 1) * (Decimal(1) - Decimal(str(alpha_rank))))
                        .to_integral_value(rounding=ROUND_CEILING))
    if computed_rank != rank or alpha_rank + 2 * beta >= 1:
        raise ValueError('fixed rank cannot be safely represented by the underlying routine')
    bound = rank_risk + Fraction.from_float(beta)
    return {'calibration_scenes': n, 'rank': rank, 'alpha_rank_for_calculation': alpha_rank,
            'rank_failure_exact': str(rank_risk), 'alpha_reference_one_sided': beta,
            'target_risk_exact': str(target), 'marginal_failure_exact': str(bound),
            'marginal_failure_bound': _outward_float(bound),
            'adoption_authorized': False}


def calibrate_one_sided_policy(rows, *, policy_digest, alpha_rank, alpha_reference,
                               reference_horizon, fixed_bet=.99):
    """Calibrate with all reference risk assigned to the lower endpoint.

    The existing two-sided fixed-bet interval spends half its family risk on
    each side. Calling it with twice ``alpha_reference`` therefore yields a
    lower endpoint with one-sided failure at most ``alpha_reference``. The
    upper endpoint is not used in the score. The fixed rule, bet, horizon,
    risk allocation and calibration protocol must be set before the relevant
    data; the same conditional-mean, bounded-return and exchangeability
    assumptions as the original certificate apply.

    As a conservative interface restriction, require ``0 < alpha_reference
    < 1/2`` and ``alpha_rank + 2*alpha_reference < 1``. If the underlying
    interval is empty or another numerical error occurs, no calibration is
    returned; callers must retain the status quo. The coverage statement is
    unconditional over calibration randomness, not conditional on success.
    Floating-point bisection and arithmetic are not formally verified.
    """
    if (isinstance(alpha_reference, bool) or not isinstance(alpha_reference, Real)
            or not math.isfinite(alpha_reference) or not 0 < alpha_reference < .5):
        raise ValueError('one-sided reference risk must be finite and in (0, 1/2)')
    beta = float(alpha_reference)
    underlying = calibrate_marginal_policy(
        rows, policy_digest=policy_digest, alpha_rank=alpha_rank,
        alpha_reference=2 * beta, reference_horizon=reference_horizon,
        fixed_bet=fixed_bet,
    )
    n, rank = len(underlying.scene_ids), underlying.rank
    rank_risk = Fraction(max(0, n + 1 - rank), n + 1)
    total = rank_risk + Fraction.from_float(beta)
    return OneSidedPolicyCalibration(underlying, beta, 2 * beta,
                                     str(rank_risk), str(total), _outward_float(total))


def apply_one_sided_policy(calibration, proposal, *, policy_digest):
    """Return the same non-authorizing proposal interface as the base method."""
    if not isinstance(calibration, OneSidedPolicyCalibration):
        raise ValueError('a one-sided calibration is required')
    return apply_marginal_policy(calibration.underlying, proposal, policy_digest=policy_digest)


def prepare_fixed_rank_policy(rows, *, policy_digest, rank, total_risk,
                              reference_horizon, fixed_bet=.99):
    """Fail closed if fixed-rank calibration or its input checks fail.

    No exception, including an empty two-sided interval, is treated as a valid
    calibration. The exception class is retained for diagnosis. This does not
    attest that the caller fixed the policy, rank and risk before the data.
    """
    try:
        rows = tuple(rows)
        allocation = allocate_fixed_rank_risk(len(rows), rank, total_risk)
        result = calibrate_one_sided_policy(
            rows, policy_digest=policy_digest, alpha_rank=allocation['alpha_rank_for_calculation'],
            alpha_reference=allocation['alpha_reference_one_sided'],
            reference_horizon=reference_horizon, fixed_bet=fixed_bet,
        )
        if result.underlying.rank != rank or Fraction(result.marginal_failure_exact) > Fraction(str(total_risk)):
            raise ValueError('computed rank or risk differs from fixed allocation')
        return OneSidedPolicyState(result, None)
    except Exception as error:
        return OneSidedPolicyState(None, type(error).__name__)


def apply_prepared_one_sided_policy(state, proposal, *, policy_digest):
    """On failed calibration return the declared status quo, never a target."""
    if not isinstance(state, OneSidedPolicyState):
        raise ValueError('an explicit calibration state is required')
    if state.calibration is None:
        baseline = getattr(proposal, 'baseline', None)
        if isinstance(baseline, bool) or not isinstance(baseline, Integral) or baseline < 0:
            raise ValueError('a declared status-quo index is required to abstain')
        return {'selected': int(baseline), 'lower_bound': None,
                'status': 'abstain_calibration_failed', 'adoption_authorized': False}
    return apply_one_sided_policy(state.calibration, proposal, policy_digest=policy_digest)
