"""Integrity checks for the paired projection pilot, not performance claims."""
import copy

import pytest

from scripts.pilot_jaxnav_point_shortcut import compare


def result():
    return {'status': 'feasible', 'suggested_index': 1, 'selected_index': 0,
            'unsupported_targets': [], 'adopted': False, 'adoption_authorized': False,
            'conditional_certificate': False, 'formal_arithmetic_verified': False,
            'status_certified': False, 'intervals_certified': False,
            'regret_upper_bound': None, 'diagnostic_regret_estimate': .2,
            'intervals': [{'target': 0, 'status': 'feasible', 'lower': 0., 'upper': 0.},
                          {'target': 1, 'status': 'feasible', 'lower': .1, 'upper': .2}]}


def test_compare_checks_every_interval_and_archived_decision():
    a = result()
    b = copy.deepcopy(a)
    expected = {'status': 'feasible', 'selected': 1}
    assert compare(a, b, expected) == 0.
    b['intervals'][1]['upper'] += .001
    with pytest.raises(ValueError, match='finite interval'):
        compare(a, b, expected)
    b = copy.deepcopy(a)
    b['suggested_index'] = 0
    with pytest.raises(ValueError, match='selection'):
        compare(a, b, expected)
    with pytest.raises(ValueError, match='selection'):
        compare(a, a, {'status': 'feasible', 'selected': 0})


def test_compare_rejects_changed_guards_and_nonfinite_values():
    a = result()
    b = copy.deepcopy(a)
    b['adoption_authorized'] = True
    with pytest.raises(ValueError, match='guard'):
        compare(a, b, {'status': 'feasible', 'selected': 1})
    b = copy.deepcopy(a)
    b['intervals'][1]['lower'] = float('nan')
    with pytest.raises(ValueError, match='finite interval'):
        compare(a, b, {'status': 'feasible', 'selected': 1})
