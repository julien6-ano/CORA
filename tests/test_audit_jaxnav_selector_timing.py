import copy

import pytest

from scripts import audit_jaxnav_selector_timing as audit


def entry(indices, duration=0.1):
    return {'queries': [{'step': step, 'index': index, 'value': float(index)}
                        for step, index in enumerate(indices)],
            'duration_seconds': duration}


def example():
    fixed = entry(range(12))
    methods = {name: copy.deepcopy(fixed) for name in audit.FIXED}
    methods['capped_rage'] = entry(range(1, 13), 0.02)
    methods['alieva_single_phase'] = entry(range(2, 14), 0.03)
    row = {'seed': 17, 'methods': methods}
    data = {'failures': [], 'records': {f'{c}/restricted_12': [copy.deepcopy(row)]
                                         for c in audit.CONTEXTS}}
    return data, {c: {17} for c in audit.CONTEXTS}


def test_time_is_a_bundle_and_overlaps_are_distinct_queries():
    data, seeds = example()
    result = audit.analyze(data, seeds)['isolated']
    assert result['timings']['fixed_bundle']['median_seconds'] == 0.1
    assert result['timings']['capped_rage']['median_seconds'] == 0.02
    assert result['distinct_query_count_ranges']['all_three_union'] == [14, 14]
    assert result['distinct_query_count_ranges']['cora_rage_shared'] == [11, 11]


def test_refuses_separately_timed_control_or_different_observations():
    data, seeds = example()
    data['records']['isolated/restricted_12'][0]['methods']['best_observed']['duration_seconds'] = 1.
    with pytest.raises(ValueError, match='share timing'):
        audit.analyze(data, seeds)
    data, seeds = example()
    data['records']['isolated/restricted_12'][0]['methods']['point_estimate']['queries'][0]['value'] = 99.
    with pytest.raises(ValueError, match='share timing'):
        audit.analyze(data, seeds)


def test_refuses_missing_scenes_invalid_queries_and_timings():
    data, seeds = example()
    with pytest.raises(ValueError, match='scene count'):
        audit.analyze(data, {'isolated': {17, 18}, 'shared': {17}})
    data['records']['isolated/restricted_12'][0]['methods']['capped_rage']['queries'][0]['step'] = 1
    with pytest.raises(ValueError, match='invalid query'):
        audit.analyze(data, seeds)
    with pytest.raises(ValueError, match='duration'):
        audit.describe([float('nan')])


def test_refuses_disagreement_for_shared_deterministic_queries():
    data, seeds = example()
    data['records']['shared/restricted_12'][0]['methods']['capped_rage']['queries'][0]['value'] = 99.
    with pytest.raises(ValueError, match='inconsistent return'):
        audit.analyze(data, seeds)
