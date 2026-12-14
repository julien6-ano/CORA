"""Behavioural checks for the optional decision-only compatible-set API."""
from types import SimpleNamespace

import numpy as np
import pytest

from cora.reconfiguration.identified_lower import identified_lower_decision
from cora.reconfiguration.identified_set import identified_intervals


FEATURES = np.array([[1., 0., 0.], [1., 1., 0.],
                     [1., 0., 1.], [1., 1., 1.]])


def rows(result):
    return {row['target']: row for row in result['lower_bounds']}


def assert_closed(result):
    assert result['selected_index'] == result['baseline'] == 0
    assert not result['adopted'] and not result['adoption_authorized']
    assert not result['conditional_certificate'] and not result['lower_bounds_certified']
    assert not result['formal_arithmetic_verified'] and not result['status_certified']
    assert not result['upper_bounds_computed']
    assert result['regret_upper_bound'] is None and result['diagnostic_regret_estimate'] is None
    assert 'intervals' not in result
    assert all('upper' not in row and 'radius' not in row for row in result['lower_bounds'])


def test_noisy_boxes_preserve_full_lower_decision_and_save_one_lp_per_target(monkeypatch):
    import cora.reconfiguration.identified_lower as module

    kwargs = dict(features=FEATURES, experiments=[0, 1, 2],
                  observation_lower=[.45, .78, .67], observation_upper=[.55, .82, .73],
                  costs=[0., .01, .01, .02], structural_bound=.05,
                  assumptions_established=True)
    full = identified_intervals(**kwargs)
    original = module.linprog
    calls = []

    def counted(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(module, 'linprog', counted)
    lower = identified_lower_decision(**kwargs)
    assert full['status'] == lower['status'] == 'feasible'
    assert lower['suggested_index'] == full['suggested_index']
    assert len(calls) == 1 + (len(FEATURES) - 1)
    for row in full['intervals']:
        assert rows(lower)[row['target']]['lower'] == pytest.approx(row['lower'], abs=1e-8)
    assert_closed(lower)


def test_unbounded_without_support_and_bounded_by_public_support():
    x = [[1., 0.], [1., 1.]]
    kwargs = dict(features=x, experiments=[0], observation_lower=[.5],
                  observation_upper=[.5], costs=[0., .1])
    full = identified_intervals(**kwargs)
    lower = identified_lower_decision(**kwargs)
    assert full['status'] == lower['status'] == 'unsupported'
    assert full['unsupported_targets'] == lower['unsupported_targets'] == [1]
    assert rows(lower)[1]['status'] == 'unbounded_below'
    assert rows(lower)[1]['lower'] is None and lower['suggested_index'] == 0
    assert_closed(lower)

    bounded_full = identified_intervals(**kwargs, return_bounds=(0., 1.))
    bounded_lower = identified_lower_decision(**kwargs, return_bounds=(0., 1.))
    assert bounded_full['status'] == bounded_lower['status'] == 'feasible'
    assert rows(bounded_lower)[1]['lower'] == pytest.approx(bounded_full['intervals'][1]['lower'])
    assert bounded_lower['suggested_index'] == bounded_full['suggested_index']
    assert_closed(bounded_lower)


def test_one_sided_return_support_is_not_silently_admitted():
    with pytest.raises(ValueError, match='return bounds'):
        identified_lower_decision([[1.], [1.]], [0], [0.], [0.], [0., 0.],
                                  return_bounds=[[0., 1.], [0., np.inf]])


def test_missing_baseline_observation_keeps_lp_route_and_declared_costs():
    kwargs = dict(features=[[1., 0.], [1., 1.]], experiments=[1],
                  observation_lower=[.7], observation_upper=[.7],
                  costs=[0., .1], structural_bound=.05, return_bounds=(0., 1.))
    full = identified_intervals(**kwargs)
    lower = identified_lower_decision(**kwargs, analytic_observed=True)
    assert lower['status'] == full['status'] == 'feasible'
    assert lower['observed_point_shortcuts'] == 0
    assert lower['suggested_index'] == full['suggested_index']
    assert rows(lower)[1]['lower'] == pytest.approx(full['intervals'][1]['lower'], abs=1e-8)
    assert_closed(lower)
    with pytest.raises(ValueError, match='finite cost'):
        identified_lower_decision([[1.], [1.]], [0], [0.], [0.], [0., np.inf])


def test_supported_nonbaseline_can_be_suggested_while_another_target_is_unbounded():
    x = [[1., 0.], [1., 0.], [1., 1.]]
    kwargs = dict(features=x, experiments=[0, 1], observation_lower=[.2, .7],
                  observation_upper=[.2, .7], costs=[0., .1, 0.], structural_bound=.3)
    full = identified_intervals(**kwargs)
    lower = identified_lower_decision(**kwargs, analytic_observed=True)
    assert lower['status'] == full['status'] == 'unsupported'
    assert lower['unsupported_targets'] == full['unsupported_targets'] == [2]
    assert lower['suggested_index'] == full['suggested_index'] == 1
    assert rows(lower)[1]['lower'] == pytest.approx(.4)
    assert rows(lower)[2]['status'] == 'unbounded_below'
    assert_closed(lower)


def test_point_shortcut_saves_lower_objectives_and_requires_point_baseline(monkeypatch):
    import cora.reconfiguration.identified_lower as module

    kwargs = dict(features=FEATURES, experiments=[0, 1, 2],
                  observation_lower=[.5, .8, .67], observation_upper=[.5, .8, .73],
                  costs=[0., .01, .01, .02], structural_bound=.05)
    calls, original = [], module.linprog

    def counted(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(module, 'linprog', counted)
    lower = identified_lower_decision(**kwargs, analytic_observed=True)
    assert lower['observed_point_shortcuts'] == 1
    assert len(calls) == 1 + (len(FEATURES) - 1) - 1
    assert rows(lower)[1]['lower'] == pytest.approx(.29)
    assert rows(lower)[1]['lower_diagnostics']['method'] == 'direct_point_observations'
    full = identified_intervals(**kwargs)
    assert lower['suggested_index'] == full['suggested_index']
    assert_closed(lower)

    kwargs['observation_upper'] = [.500000000001, .8, .73]
    no_shortcut = identified_lower_decision(**kwargs, analytic_observed=True)
    assert no_shortcut['observed_point_shortcuts'] == 0


def test_incompatible_model_fails_before_any_shortcut():
    result = identified_lower_decision(FEATURES, range(4), [0., 0., 0., 1.],
                                       [0., 0., 0., 1.], [0., 0., 0., 0.],
                                       analytic_observed=True)
    assert result['status'] == 'inconsistent_model'
    assert result['lower_bounds'] == []
    assert_closed(result)


def test_lower_solver_failure_remains_numerical_failure(monkeypatch):
    import cora.reconfiguration.identified_lower as module

    original = module.linprog

    def fails_nonzero(objective, *args, **kwargs):
        if np.any(objective):
            return SimpleNamespace(status=4, success=False, message='numerical failure', nit=0)
        return original(objective, *args, **kwargs)

    monkeypatch.setattr(module, 'linprog', fails_nonzero)
    result = identified_lower_decision([[1., 0.], [1., 1.]], [0], [.5], [.5], [0., 0.],
                                       return_bounds=(0., 1.))
    assert result['status'] == 'numerical_failure'
    assert result['suggested_index'] == 0
    assert rows(result)[1]['status'] == 'numerical_failure'
    assert_closed(result)


def test_feasibility_solver_failure_returns_no_classification_or_proposal(monkeypatch):
    import cora.reconfiguration.identified_lower as module

    monkeypatch.setattr(module, 'linprog', lambda *args, **kwargs: SimpleNamespace(
        status=4, success=False, message='feasibility failed', nit=0))
    result = identified_lower_decision([[1.], [1.]], [0], [.5], [.5], [0., 0.])
    assert result['status'] == 'numerical_failure'
    assert result['suggested_index'] == 0 and result['lower_bounds'] == []
    assert result['unsupported_targets'] == []
    assert_closed(result)


def test_upper_only_failure_is_not_detected_or_claimed_checked(monkeypatch):
    import cora.reconfiguration.identified_set as full_module

    original = full_module.linprog

    def fails_upper(objective, *args, **kwargs):
        # With one intercept and two returns, the upper objective is (0, 1, -1).
        if np.array_equal(objective, [0., 1., -1.]):
            return SimpleNamespace(status=4, success=False, message='upper LP failed', nit=0)
        return original(objective, *args, **kwargs)

    monkeypatch.setattr(full_module, 'linprog', fails_upper)
    kwargs = dict(features=[[1.], [1.]], experiments=[0], observation_lower=[.5],
                  observation_upper=[.5], costs=[0., 0.], structural_bound=.1)
    full = identified_intervals(**kwargs)
    lower = identified_lower_decision(**kwargs)
    assert full['status'] == 'numerical_failure' and lower['status'] == 'feasible'
    assert not lower['upper_bounds_computed']
    assert 'upper objectives and their possible numerical failures are not checked' in lower['limitations']
    assert_closed(lower)


def test_feasible_random_catalogues_with_bounded_support_agree():
    rng = np.random.default_rng(20261213)
    for _ in range(8):
        theta = rng.uniform(.15, .35, size=FEATURES.shape[1])
        truth = FEATURES @ theta + rng.uniform(-.02, .02, size=len(FEATURES))
        assert np.all((0 <= truth) & (truth <= 1))
        e = [0, 1, 2]
        kwargs = dict(features=FEATURES, experiments=e, observation_lower=truth[e]-.02,
                      observation_upper=truth[e]+.02, costs=[0., .01, .02, .03],
                      structural_bound=.05, return_bounds=(0., 1.))
        full, lower = identified_intervals(**kwargs), identified_lower_decision(**kwargs)
        assert full['status'] == lower['status'] == 'feasible'
        assert full['suggested_index'] == lower['suggested_index']
        for row in full['intervals']:
            assert rows(lower)[row['target']]['lower'] == pytest.approx(row['lower'], abs=1e-8)
        assert_closed(lower)


def test_inputs_and_ties_keep_same_explicit_guards():
    with pytest.raises(ValueError, match='assumptions_established'):
        identified_lower_decision([[1.]], [0], [0.], [0.], [0.], assumptions_established='yes')
    with pytest.raises(ValueError, match='analytic_observed'):
        identified_lower_decision([[1.]], [0], [0.], [0.], [0.], analytic_observed='yes')
    for measured, expected in ((.9e-8, 0), (1.1e-8, 1)):
        result = identified_lower_decision([[1., 0.], [1., 1.]], [0, 1], [0., measured],
                                           [0., measured], [0., 0.], analytic_observed=True)
        assert result['suggested_index'] == expected
        assert_closed(result)
