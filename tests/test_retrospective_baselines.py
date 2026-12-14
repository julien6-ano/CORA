import copy

import numpy as np
import pytest

from cora.reconfiguration.retrospective_baselines import (
    budget_from_scene,
    evaluate_selection,
    fresh_brasier_keys,
    jaxnav_observer,
    public_from_scene,
    run_selector,
)


def scene():
    return {
        'domain': 'jaxnav', 'context': 'isolated', 'scene_seed': 12,
        'states': [[0, 0], [0, 1], [1, 0], [1, 1]],
        'features': [[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
        'costs': [.1, 0., .1, .2], 'baseline': 1,
        'accessible': [0, 1, 2], 'targets': [0, 1, 2, 3],
        'experiments': [1, 0], 'reference_means': [1., 0., 2., 4.],
        'metadata': {'prefix': 2, 'reference_radii': [0.] * 4,
                     'reference_kind': 'deterministic'},
    }


def choose(public, observe, budgets, seed, config):
    assert public.noop == 1
    assert not hasattr(public, 'reference_means')
    assert not hasattr(public, 'means')
    observe(0, 0)
    observe(2, 1)
    return [{'budget': budgets[0], 'selected_index': 3}], []


def test_guarded_replay_hides_reference_and_can_select_untested_target():
    s = scene()
    result = run_selector(s, choose, jaxnav_observer(s), seed=3, config={})
    assert result['status'] == 'ok'
    assert result['selected_index'] == 3
    assert result['budget'] == 2 and result['certificate'] is False
    assert result['process_peak_rss_kib'] > 0
    assert result['memory_scope'].startswith('process-wide high-water mark')
    assert [q['index'] for q in result['queries']] == [0, 2]
    assert budget_from_scene(s) == 2
    assert public_from_scene(s).noop == 1
    evaluated = evaluate_selection(s, result['selected_index'], 2)
    assert evaluated['selected_gain'] == pytest.approx(3.8)
    assert evaluated['selected_regret'] == pytest.approx(0.)
    assert evaluated['cora_minus_baseline_regret'] == pytest.approx(1.9)


@pytest.mark.parametrize('bad_query', [
    lambda q: q(3, 0),  # inaccessible to experiment
    lambda q: q(0, 1),  # skipped stream index
    lambda q: q(0, False),  # boolean is not a step
    lambda q: (q(0, 0), q(0, 1), q(0, 2)),  # exhausted budget
])
def test_bad_queries_are_explicit_failures_with_status_quo_fallback(bad_query):
    s = scene()
    def malicious(public, query, budgets, seed, config):
        bad_query(query)
        return [{'budget': budgets[0], 'selected_index': 2}], []
    result = run_selector(s, malicious, jaxnav_observer(s), seed=0, config={})
    assert result['status'] == 'failed' and result['selected_index'] == 1
    assert result['exception_type'] == 'ValueError'
    assert len(result['queries']) <= result['budget']


def test_failure_to_return_valid_target_is_recorded_not_scored_as_success():
    s = scene()
    s['targets'] = [0, 1, 2]
    def choose_unreachable(public, query, budgets, seed, config):
        return [{'budget': budgets[0], 'selected_index': 3}], []
    result = run_selector(s, choose_unreachable, jaxnav_observer(s), seed=0, config={})
    assert result['status'] == 'failed' and result['selected_index'] == 1
    assert 'deployment target' in result['message']


def test_brasier_fresh_keys_repeat_deterministically_and_exclude_archive():
    s = scene()
    s.update(domain='brasier', context='forecast_day',
             seeds={'development': [], 'calibration': [1, 2],
                    'observations': [3], 'reference': [4, 5]})
    keys = fresh_brasier_keys(s, 100, 704)
    assert keys == fresh_brasier_keys(s, 100, 704)
    assert len(keys) == len(set(keys)) == 704
    assert not set(keys).intersection({1, 2, 3, 4, 5})
    assert keys != fresh_brasier_keys(s, 101, 704)
    s['seeds']['reference'].append(keys[0])
    with pytest.raises(ValueError, match='collision'):
        fresh_brasier_keys(s, 100, 704)


def test_brasier_budget_must_match_declared_counts():
    s = scene()
    s['domain'] = 'brasier'
    s['metadata']['budget'] = 4
    s['metadata']['observation_counts'] = [2, 2]
    assert budget_from_scene(s) == 4
    s['metadata']['observation_counts'][0] = 3
    with pytest.raises(ValueError, match='counts'):
        budget_from_scene(s)


def test_reference_uncertainty_propagates_only_after_choices_are_fixed():
    s = scene()
    s['metadata']['reference_radii'] = [.1, .2, .3, .4]
    v = evaluate_selection(s, 3, 2)
    assert v['paired_reference_radius'] == pytest.approx(.7)
    assert evaluate_selection(s, 2, 2)['paired_reference_radius'] == 0.
    s['metadata']['reference_radii'] = [.1]
    with pytest.raises(ValueError, match='radius'):
        evaluate_selection(s, 2, 2)


def test_public_input_cannot_mutate_original_scene_and_rejects_bad_costs():
    s = scene()
    saved = copy.deepcopy(s)
    p = public_from_scene(s)
    with pytest.raises(ValueError):
        p.costs[1] = 10.
    assert s == saved
    s['costs'][0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        public_from_scene(s)
