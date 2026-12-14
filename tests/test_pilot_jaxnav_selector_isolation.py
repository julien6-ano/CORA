import copy

import pytest

from cora.reconfiguration import external_jaxnav_comparison as implementation
from scripts import pilot_jaxnav_selector_isolation as pilot


def plan():
    return {'features': [[1., 0., 0.], [1., 0., 1.], [1., 1., 0.], [1., 1., 1.]],
            'accessible': [0, 1, 2], 'targets': [0, 1, 2, 3], 'baseline': 0,
            'counts': [4, 4, 4, 0], 'costs': [0., .1, .1, .2]}


def test_timestamped_prefix_preserves_the_original_decision_and_trace():
    p = plan()
    truth = [0., 1., 2., 3.]
    expected = implementation.run_fixed(p, 1e-8, lambda i, _: truth[i])
    archived = {'selected': expected['cora'], 'queries': expected['queries']}
    got = pilot.one_method(implementation, 'cora', p, 1e-8, archived)
    assert got['selected'] == expected['cora']
    assert got['query_count'] == 12
    assert 0 < got['wall_seconds'] <= got['bundle_wall_seconds']
    assert 0 < got['cpu_seconds'] <= got['bundle_cpu_seconds']


def test_trace_service_fails_closed_on_order_or_missing_observation():
    expected = [{'index': 1, 'step': 0, 'value': .5}]
    observe, seen = pilot.observer_from_trace(expected)
    with pytest.raises(ValueError, match='different'):
        observe(0, 0)
    assert seen == []
    assert observe(1, 0) == .5
    with pytest.raises(ValueError, match='order or count'):
        observe(1, 1)


def test_historical_target_mismatch_is_rejected():
    p = plan()
    original = implementation.run_fixed(p, 1e-8, lambda i, _: float(i))
    archived = {'selected': (original['cora'] + 1) % 4, 'queries': original['queries']}
    with pytest.raises(ValueError, match='differs'):
        pilot.one_method(implementation, 'cora', p, 1e-8, archived)
    archived['selected'] = original['cora']
    with pytest.raises(ValueError, match='status differs'):
        pilot.one_method(implementation, 'cora', p, 1e-8, archived, 'not-the-status')


def test_common_archived_queries_must_have_the_same_return():
    queries = [{'index': i, 'step': i, 'value': float(i)} for i in range(12)]
    archived = {name: {'queries': copy.deepcopy(queries)} for name in pilot.METHODS}
    pilot.validate_shared_observations(archived)
    archived['capped_rage']['queries'][0]['value'] = 999.
    with pytest.raises(ValueError, match='inconsistent return'):
        pilot.validate_shared_observations(archived)


def test_summary_uses_scene_medians_not_repetitions_as_scenes():
    def item(context, seed, timings):
        return {'context': context, 'seed': seed,
                'repetitions': [{'measurements': {method: {'wall_seconds': v, 'cpu_seconds': v}
                                                   for method in pilot.METHODS}}
                                for v in timings]}
    units = [item('isolated', 1, [1., 100., 1.]), item('isolated', 2, [3., 3., 3.]),
             item('shared', 1, [2., 2., 2.]), item('shared', 2, [4., 4., 4.])]
    got = pilot.summarize(units)
    assert got['isolated']['scenes'] == 2
    assert got['isolated']['methods']['cora']['median_of_scene_medians_wall_seconds'] == 2.
    assert got['isolated']['methods']['cora']['scene_medians_wall_range_seconds'] == [1., 3.]
    duplicate = copy.deepcopy(units)
    duplicate[1]['seed'] = 1
    with pytest.raises(ValueError, match='duplicated'):
        pilot.summarize(duplicate)
