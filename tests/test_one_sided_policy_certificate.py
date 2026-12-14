"""One-sided selected-proposal calibration and finite-sample sanity checks."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from cora.reconfiguration.fixed_bet_h3 import fixed_bet_paired_intervals
from cora.reconfiguration.marginal_policy_certificate import (
    ProposalObservation, apply_marginal_policy, calibrate_marginal_policy,
)
from cora.reconfiguration.one_sided_policy_certificate import (
    allocate_fixed_rank_risk, apply_one_sided_policy, apply_prepared_one_sided_policy,
    calibrate_one_sided_policy, prepare_fixed_rank_policy,
)


DIGEST = 'a' * 64


def rows(n=4, episodes=32):
    return [ProposalObservation(str(i), 1, 0, .3, .01, (i,),
                                tuple(range(1000+i*episodes, 1000+(i+1)*episodes)),
                                np.array([[.4]*episodes, [.6]*episodes]))
            for i in range(n)]


def test_one_sided_uses_same_lower_endpoint_as_double_two_sided_risk():
    bank = np.array([[.1, .2, .4, .3], [.2, .3, .45, .2]])
    beta = .05
    original = fixed_bet_paired_intervals(bank, 0, beta)
    used = fixed_bet_paired_intervals(bank, 0, 2*beta)
    assert used['lower'][0] >= original['lower'][0]
    assert used['lower'][0] > original['lower'][0]


def test_exhaustive_one_sided_bernoulli_coverage_at_fixed_sample_size():
    n, beta = 8, .1
    for p in (.01, .1, .3, .5, .7, .9, .99):
        failure = 0.
        for sample in itertools.product((0., 1.), repeat=n):
            values = np.asarray(sample)
            bound = fixed_bet_paired_intervals(np.vstack((np.zeros(n), values)), 0, 2*beta)
            if bound['lower'][0] > p:
                successes = int(values.sum())
                failure += p**successes * (1-p)**(n-successes)
        assert failure <= beta + 1e-12


def test_calibration_preserves_rule_keys_and_improves_threshold():
    data = rows()
    original = calibrate_marginal_policy(data, policy_digest=DIGEST, alpha_rank=.2,
                                        alpha_reference=.1, reference_horizon=32)
    one = calibrate_one_sided_policy(data, policy_digest=DIGEST, alpha_rank=.2,
                                     alpha_reference=.1, reference_horizon=32)
    assert one.underlying.threshold <= original.threshold
    assert one.underlying.threshold < original.threshold
    assert one.alpha_reference_one_sided == .1
    assert one.alpha_reference_two_sided == .2
    assert one.marginal_failure_bound == pytest.approx(.3)
    assert one.underlying.reference_organization_episodes == original.reference_organization_episodes
    assert one.underlying.decision_organization_episodes == original.decision_organization_episodes
    future = ProposalObservation('future', 1, 0, .3, .01, (999,))
    prior = apply_marginal_policy(original, future, policy_digest=DIGEST)
    newer = apply_one_sided_policy(one, future, policy_digest=DIGEST)
    assert newer['lower_bound'] >= prior['lower_bound']
    assert not newer['adoption_authorized']
    assert not one.adoption_authorized


def test_vacuity_and_declared_data_separation_are_preserved():
    data = rows(n=3)
    one = calibrate_one_sided_policy(data, policy_digest=DIGEST, alpha_rank=.2,
                                     alpha_reference=.1, reference_horizon=32)
    assert math.isinf(one.underlying.threshold)
    future = ProposalObservation('future', 1, 0, .3, .01, (999,))
    assert apply_one_sided_policy(one, future, policy_digest=DIGEST)['status'] == 'abstain_vacuous'
    with pytest.raises(ValueError):
        apply_one_sided_policy(one, replace(future, decision_keys=data[0].reference_keys),
                               policy_digest=DIGEST)


@pytest.mark.parametrize('bad', [0., .5, 1., float('nan'), True, None])
def test_invalid_one_sided_error_is_rejected(bad):
    with pytest.raises(ValueError):
        calibrate_one_sided_policy(rows(), policy_digest=DIGEST, alpha_rank=.2,
                                   alpha_reference=bad, reference_horizon=32)


def test_conservative_total_budget_restriction():
    with pytest.raises(ValueError):
        calibrate_one_sided_policy(rows(), policy_digest=DIGEST, alpha_rank=.9,
                                   alpha_reference=.1, reference_horizon=32)


def test_exact_rank_risk_and_remaining_budget_are_not_optimistically_rounded():
    allocation = allocate_fixed_rank_risk(68, 67, .05)
    assert Fraction(allocation['rank_failure_exact']) == Fraction(2, 69)
    assert Fraction(allocation['marginal_failure_exact']) <= Fraction(1, 20)
    assert Fraction.from_float(allocation['alpha_reference_one_sided']) <= Fraction(1, 20) - Fraction(2, 69)
    assert Fraction.from_float(allocation['marginal_failure_bound']) >= Fraction(allocation['marginal_failure_exact'])
    assert .021 < allocation['alpha_reference_one_sided'] < .022


def test_fixed_rank_matches_order_statistic_and_fails_closed():
    state = prepare_fixed_rank_policy(rows(), policy_digest=DIGEST, rank=4, total_risk=.3,
                                      reference_horizon=32)
    assert state.calibration is not None
    assert state.calibration.underlying.rank == 4
    assert Fraction(state.calibration.marginal_failure_exact) <= Fraction(3, 10)
    assert not state.adoption_authorized
    future = ProposalObservation('future', 1, 0, .3, .01, (999,))
    assert not apply_prepared_one_sided_policy(state, future, policy_digest=DIGEST)['adoption_authorized']
    # Impossible rank and malformed bank both return an explicit failure
    # state; the only numerical proposal is the declared status quo.
    for data, rank in ((rows(), 0), ([replace(rows()[0], target_cost=-1.)] + rows()[1:], 4)):
        failed = prepare_fixed_rank_policy(data, policy_digest=DIGEST, rank=rank,
                                           total_risk=.3, reference_horizon=32)
        assert failed.calibration is None and failed.error_type == 'ValueError'
        assert apply_prepared_one_sided_policy(failed, future, policy_digest=DIGEST) == {
            'selected': 0, 'lower_bound': None, 'status': 'abstain_calibration_failed',
            'adoption_authorized': False,
        }


def test_empty_interval_failure_returns_status_quo(monkeypatch):
    def empty(*args, **kwargs):
        raise RuntimeError('empty paired reference interval')
    monkeypatch.setattr('cora.reconfiguration.one_sided_policy_certificate.calibrate_one_sided_policy', empty)
    failed = prepare_fixed_rank_policy(rows(), policy_digest=DIGEST, rank=4, total_risk=.3,
                                       reference_horizon=32)
    future = ProposalObservation('future', 1, 0, .3, .01, (999,))
    result = apply_prepared_one_sided_policy(failed, future, policy_digest=DIGEST)
    assert failed.calibration is None and failed.error_type == 'RuntimeError'
    assert result['selected'] == 0 and result['status'] == 'abstain_calibration_failed'
    assert result['adoption_authorized'] is False


@pytest.mark.parametrize('n,rank,risk', [(68, 66, .04), (3, 4, .2), (0, 0, .1),
                                          (True, 1, .2), (68, True, .2), (68, 67, float('nan'))])
def test_invalid_fixed_rank_allocations_are_rejected(n, rank, risk):
    with pytest.raises(ValueError):
        allocate_fixed_rank_risk(n, rank, risk)
