import numpy as np
import pytest

from cora.benchmarks.conservative_linear import run_conservative_linear
from cora.benchmarks.problems import PublicProblem


def problem(restricted=False, targets=None):
    bits = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    return PublicProblem(
        'conservative_test', bits, np.array([0., .1, .2, .3]), np.ones(4, bool),
        ((), (0,), (1,)), 0., 'fixed-controller',
        experiment_indices=(0, 1, 2) if restricted else None,
        decision_indices=targets,
    )


def test_guarded_access_count_and_deterministic_replay():
    p = problem(restricted=True)
    values = np.array([1., 2., 3., 4.])
    seen = []
    def observe(i, step):
        assert i in (0, 1, 2)
        assert step == len(seen)
        seen.append((i, step))
        return values[i]
    cfg = {'conservative_beta': 0., 'conservative_tolerance': 1.}
    decisions, logs = run_conservative_linear(p, observe, [12], 17, cfg)
    assert len(seen) == len(logs) == decisions[0]['queries'] == 12
    assert decisions[0]['selected_index'] in (0, 1, 2, 3)
    assert not decisions[0]['certified']
    assert 'no CLUCB safety' in decisions[0]['certificate_scope']
    again, second = run_conservative_linear(p, lambda i, step: values[i], [12], 17, cfg)
    assert logs == second
    assert again[0]['selected_index'] == decisions[0]['selected_index']


def test_lower_net_gain_determines_recommendation_and_costs_are_charged():
    p = problem()
    values = np.array([1., 2., 3., 4.])
    cfg = {'conservative_beta': 0., 'conservative_tolerance': 10., 'conservative_ridge': .001}
    decisions, logs = run_conservative_linear(p, lambda i, step: values[i], [200], 0, cfg)
    d = decisions[0]
    assert d['selected_index'] == 3
    assert d['diagnostic_lower_scores'][3] > d['diagnostic_lower_scores'][2]
    assert d['experiment_cost'] == pytest.approx(sum(p.costs[row['index']] for row in logs))


def test_untestable_target_can_be_recommended_using_public_features():
    p = problem(restricted=True)
    values = np.array([1., 2., 3., 4.])
    decisions, logs = run_conservative_linear(
        p, lambda i, step: values[i], [50], 0,
        {'conservative_beta': 0., 'conservative_tolerance': 10., 'conservative_ridge': .001},
    )
    assert 3 not in {row['index'] for row in logs}
    assert decisions[0]['selected_index'] == 3


def test_invalid_budgets_and_settings_do_not_query():
    p = problem()
    def forbidden(*args):
        raise AssertionError('No callback should occur')
    for budget in ([], [0], [2.5], [True]):
        with pytest.raises(ValueError, match='positive integers'):
            run_conservative_linear(p, forbidden, budget, 0, {})
    for config in ({'conservative_ridge': 0}, {'conservative_beta': float('nan')}, {'conservative_tolerance': -1}):
        with pytest.raises(ValueError):
            run_conservative_linear(p, forbidden, [4], 0, config)


def test_noop_required_in_both_pools_and_nonfinite_observation_rejected():
    p = problem(targets=(1, 2, 3))
    with pytest.raises(ValueError, match='Status quo'):
        run_conservative_linear(p, lambda *args: 0., [4], 0, {})
    p = problem()
    with pytest.raises(ValueError, match='finite'):
        run_conservative_linear(p, lambda *args: float('nan'), [4], 0, {})


def test_status_quo_fallback_does_not_claim_certificate():
    p = problem()
    decisions, logs = run_conservative_linear(
        p, lambda i, step: 0., [8], 0,
        {'conservative_beta': 100., 'conservative_tolerance': 0.},
    )
    assert all(row['index'] == p.noop for row in logs)
    assert decisions[0]['selected_index'] == p.noop
    assert not decisions[0]['certified']
