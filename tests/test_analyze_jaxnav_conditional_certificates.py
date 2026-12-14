"""Check comparisons against every tested, reachable organization."""
import copy

import pytest

from scripts.analyze_jaxnav_conditional_certificates import inspect_view, summarize


def fixture():
    diag = {'numerical_checks_passed': True}
    def row(t, lo, hi):
        return {'target': t, 'lower': lo, 'upper': hi, 'status': 'feasible',
                'lower_diagnostics': diag, 'upper_diagnostics': diag}
    intervals = [dict(target=0, status='feasible', lower=0., upper=0.),
                 row(1, .2, .2), row(2, .4, .5), row(3, .1, .1)]
    view = {'experiments': [0, 1, 3], 'radii': [0., 0., 0.],
            'selection': {'conditioned': 2, 'affine': 2, 'conditioned_status': 'feasible',
                          'intervals': intervals, 'authorized': False}}
    plan = {'baseline': 0, 'targets': [0, 1, 2, 3]}
    return view, plan, [1., 1.3, 1.6, 1.3], [0., .1, .1, .2]


def test_untested_target_exceeds_all_tested_upper_bounds():
    row = inspect_view(*fixture())
    assert row['selected_untested'] and row['strict_over_all_tested']
    assert row['positive_lower'] and row['observed_beats_all_tested']
    assert row['best_tested_upper'] == pytest.approx(.2)
    assert summarize([row])['strict_over_all_tested'] == 1


def test_a_stronger_tested_competitor_defeats_certificate():
    view, plan, values, costs = fixture()
    values[3] = 1.8
    view['selection']['intervals'][3]['lower'] = .6
    view['selection']['intervals'][3]['upper'] = .6
    with pytest.raises(ValueError, match='does not maximize'):
        inspect_view(view, plan, values, costs)


@pytest.mark.parametrize('mutation', [
    lambda v: v['radii'].__setitem__(1, .1),
    lambda v: v['selection'].__setitem__('authorized', True),
    lambda v: v['selection']['intervals'][1].__setitem__('upper', .3),
    lambda v: v['selection']['intervals'][2]['lower_diagnostics'].__setitem__('numerical_checks_passed', False),
    lambda v: v['selection']['intervals'].append(copy.deepcopy(v['selection']['intervals'][0])),
])
def test_reject_incomplete_or_inconsistent_evidence(mutation):
    view, plan, values, costs = fixture()
    mutation(view)
    with pytest.raises(ValueError):
        inspect_view(view, plan, values, costs)
