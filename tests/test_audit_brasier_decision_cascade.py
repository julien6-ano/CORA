from decimal import Decimal

import pytest

from scripts.audit_brasier_decision_cascade import inspect_precheck
from cora.reconfiguration.lower_decision_cascade import lower_decision_cascade


def test_cascade_checks_witness_with_binary_observations_and_historical_selection():
    scene = {'features': [[1., 0.], [1., 1.], [1., 2.]],
             'experiments': [0, 1], 'means': [.5, .55], 'radii': [.1, .1],
             'costs': [0., .01, .02], 'baseline': 0, 'targets': [0, 1, 2],
             'structural_bound': Decimal('.1')}
    selection = {'methods': {'cora': 0}, 'adoption_authorized': False}
    checked = inspect_precheck(scene, selection)
    assert checked['historical_abstention_matches'] and checked['assumed_support_witness']

    def fake_route(**kwargs):
        output = lower_decision_cascade(**kwargs)
        output['decision_route'] = 'lower_projection'
        return output

    with pytest.raises(ValueError, match='expected non-authorizing constant witness'):
        inspect_precheck(scene, selection, precheck=fake_route)
