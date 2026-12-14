"""Finite examples for the selected-proposal marginal certificate."""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from cora.reconfiguration.marginal_policy_certificate import (
    ProposalObservation, apply_marginal_policy, calibrate_marginal_policy,
)


DIGEST = 'a' * 64


def calibration_rows(*, target_value=.8, prediction=.5, count=4, n=64):
    return [ProposalObservation(f'cal-{i}', 1, 0, prediction, .1,
                                (1000+i,), tuple(range(10000+i*n, 10000+(i+1)*n)),
                                np.array([[.2]*n, [target_value]*n]))
            for i in range(count)]


def calibrate(rows, **kwargs):
    return calibrate_marginal_policy(rows, policy_digest=DIGEST, alpha_rank=.2,
                                     alpha_reference=.1, reference_horizon=64, **kwargs)


def proposal(prediction=.5, *, scene_id='future', target=1, key=999):
    return ProposalObservation(scene_id, target, 0, prediction, .1 if target else 0., (key,))


def test_positive_case_uses_only_selected_and_baseline_reference_and_fails_closed():
    calibration = calibrate(calibration_rows())
    selected = apply_marginal_policy(calibration, proposal(), policy_digest=DIGEST)
    assert calibration.rank == 4
    assert calibration.reference_organization_episodes == 4 * 2 * 64
    assert calibration.decision_organization_episodes == 4
    assert selected['selected'] == 1
    assert 0 < selected['lower_bound'] <= .5  # actual synthetic gain = .8-.2-.1
    assert not selected['adoption_authorized']
    assert not calibration.adoption_authorized


def test_overoptimistic_policy_abstains_and_status_quo_needs_no_bank():
    calibration = calibrate(calibration_rows(target_value=.1))
    selected = apply_marginal_policy(calibration, proposal(), policy_digest=DIGEST)
    assert selected['selected'] == 0
    assert selected['status'] == 'abstain'
    baseline = ProposalObservation('baseline', 0, 0, -.2, 0., (123,))
    rows = calibration_rows(count=3) + [baseline]
    assert calibrate(rows).reference_organization_episodes == 3 * 2 * 64
    assert apply_marginal_policy(calibration, proposal(target=0), policy_digest=DIGEST)['lower_bound'] == 0


def test_signed_scores_are_preserved_and_rank_ties_are_conservative():
    # For baseline proposals the true gain is exactly zero and score equals
    # the rule's prediction.  Enumerating all exchangeable permutations also
    # exercises negative scores and ties without assuming Gaussian noise.
    scores = (-.4, -.4, -.2, -.1, .2)
    misses = 0
    for ordering in itertools.permutations(scores):
        rows = [ProposalObservation(f'{i}', 0, 0, value, 0., (i,))
                for i, value in enumerate(ordering[:4])]
        calibration = calibrate(rows)
        assert calibration.upper_scores == ordering[:4]
        misses += ordering[4] > calibration.threshold
    assert misses / math.factorial(5) <= .2
    negative = calibrate([ProposalObservation(str(i), 0, 0, -.1, 0., (i,)) for i in range(4)])
    assert negative.threshold == -.1
    assert apply_marginal_policy(negative, proposal(.01), policy_digest=DIGEST)['lower_bound'] == pytest.approx(.11)


def test_small_calibration_set_fails_closed_with_vacuous_threshold():
    calibration = calibrate(calibration_rows(count=3))
    assert calibration.rank == 4 and math.isinf(calibration.threshold)
    selected = apply_marginal_policy(calibration, proposal(), policy_digest=DIGEST)
    assert selected == {'selected': 0, 'lower_bound': None, 'status': 'abstain_vacuous',
                        'adoption_authorized': False}


def test_predicted_net_gain_and_transition_cost_are_not_confused():
    rows = calibration_rows()
    with_cost = calibrate(rows)
    without_cost = calibrate([replace(r, target_cost=0.) for r in rows])
    assert with_cost.threshold == pytest.approx(without_cost.threshold + .1)


def test_bad_partition_and_data_are_rejected():
    rows = calibration_rows()
    for bad in [
        replace(rows[0], decision_keys=(rows[0].reference_keys[0],)),
        replace(rows[0], reference_keys=rows[0].reference_keys[:-1]),
        replace(rows[0], paired_reference_returns=np.array([[.2]*64, [1.01]*64])),
        replace(rows[0], target_cost=-.1),
        replace(rows[0], predicted_net_gain=float('nan')),
        replace(rows[0], target=0, target_cost=0.),  # unexpected reference bank
    ]:
        with pytest.raises(ValueError):
            calibrate([bad] + rows[1:])
    with pytest.raises(ValueError):
        calibrate([rows[0], replace(rows[1], decision_keys=rows[0].decision_keys)] + rows[2:])
    with pytest.raises(ValueError):
        calibrate([rows[0], replace(rows[1], scene_id=rows[0].scene_id)] + rows[2:])


def test_future_must_not_reuse_scene_or_keys_or_reference_data():
    rows = calibration_rows()
    calibration = calibrate(rows)
    for future in [proposal(scene_id=rows[0].scene_id), proposal(key=rows[0].reference_keys[0]),
                   replace(proposal(), reference_keys=(7,))]:
        with pytest.raises(ValueError):
            apply_marginal_policy(calibration, future, policy_digest=DIGEST)
    with pytest.raises(ValueError):
        apply_marginal_policy(calibration, proposal(), policy_digest='b'*64)


def test_unverified_catalogue_index_never_authorizes_deployment():
    # This API has no catalogue or graph. The returned index is a declared
    # proposal, not evidence that the target exists or can be reached.
    rows = [ProposalObservation(str(i), 0, 0, 0., 0., (i,)) for i in range(4)]
    calibration = calibrate(rows)
    future = ProposalObservation('future', 999, 0, .3, 0., (9999,))
    result = apply_marginal_policy(calibration, future, policy_digest=DIGEST)
    assert result['selected'] == 999
    assert result['status'] == 'conditional_proposal'
    assert result['adoption_authorized'] is False
