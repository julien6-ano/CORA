"""Support-only selection and equal-query replay controls."""
import copy

import numpy as np
import pytest

from cora.reconfiguration.identified_set import identified_intervals
from scripts.analyze_support_only_jaxnav import evaluate_view, summarize, support_only_selection


def test_support_only_rule_matches_independent_compatible_set_program():
    features = np.array([[1., 0., 0.], [1., 1., 0.], [1., 0., 1.], [1., 1., 1.]])
    observed = [0, 1, 2]
    means = [0., 2., -1.]
    costs = [0., .5, .2, .1]
    selected = support_only_selection(observed, means, costs, 0, list(range(4)), support=(-5, 5))
    fit = identified_intervals(features, observed, means, means, costs, baseline=0,
                               targets=list(range(4)), structural_bound=5., return_bounds=(-5., 5.))
    assert selected == fit['suggested_index'] == 1
    assert fit['adoption_authorized'] is False
    untested = next(r for r in fit['intervals'] if r['target'] == 3)
    assert untested['lower'] <= 0.


def test_status_quo_wins_ties_and_support_is_required():
    assert support_only_selection([0, 1], [.5, .6], [0., .1], 0, [0, 1], (-1, 1)) == 0
    with pytest.raises(ValueError, match='support'):
        support_only_selection([0, 1], [.5, 1.1], [0., .1], 0, [0, 1], (-1, 1))
    with pytest.raises(ValueError, match='costs'):
        support_only_selection([0, 1], [.5, .6], [0., -.1], 0, [0, 1], (-1, 1))


def fixture():
    n = 13
    plan = {'features': np.ones((n, 1)).tolist(), 'accessible': list(range(n)),
            'targets': list(range(n)), 'baseline': 0}
    values = np.arange(n, dtype=float)
    costs = np.zeros(n)
    queries = [{'index': i, 'step': i, 'value': float(values[i])} for i in range(12)]
    row = {'selected': 9, 'regret': 3., 'queries': queries}
    return plan, values, costs, {'capped_rage': copy.deepcopy(row),
                                 'alieva_single_phase': copy.deepcopy(row)}


def test_feedback_is_accessible_ordered_and_same_budget():
    p, v, c, archived = fixture()
    result = evaluate_view(p, v, c, archived, seed=10)
    assert result['probes'] == list(range(12))
    assert result['selected'] == 11
    assert result['regret'] == 1.
    assert result['comparators']['capped_rage']['difference'] == -2.
    assert all(r['queries'] == 12 for r in result['comparators'].values())
    changed = copy.deepcopy(archived)
    changed['capped_rage']['queries'][0]['index'] = 13
    with pytest.raises(ValueError, match='query'):
        evaluate_view(p, v, c, changed, seed=10)
    changed = copy.deepcopy(archived)
    changed['capped_rage']['queries'].pop()
    with pytest.raises(ValueError, match='budget'):
        evaluate_view(p, v, c, changed, seed=10)
    changed = copy.deepcopy(archived)
    changed['capped_rage']['regret'] = 2.
    with pytest.raises(ValueError, match='regret'):
        evaluate_view(p, v, c, changed, seed=10)
    out_of_support = v.copy()
    out_of_support[-1] = 2_000_000.
    with pytest.raises(ValueError, match='exhaustive reference'):
        evaluate_view(p, out_of_support, c, archived, seed=10)


def test_selection_does_not_depend_on_hidden_catalog_values():
    p, v, c, archived = fixture()
    original = support_only_selection(list(range(12)), v[:12], c, 0, p['targets'])
    changed = v.copy()
    changed[12] = 9999.
    assert support_only_selection(list(range(12)), changed[:12], c, 0, p['targets']) == original


def test_summaries_keep_all_scenes_and_count_ties():
    p, v, c, archived = fixture()
    rows = [evaluate_view(p, v, c, archived, seed=i) for i in range(3)]
    summary = summarize(rows, seed=42)
    assert summary['scenes'] == 3
    assert summary['comparisons']['capped_rage']['lower_tied_higher_at_1e-6'] == [3, 0, 0]
    assert summary['comparisons']['capped_rage']['bootstrap_status'] == 'constant_no_interval'
    rows[2]['seed'] = 1
    with pytest.raises(ValueError, match='distinct'):
        summarize(rows, seed=42)
