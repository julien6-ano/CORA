from copy import deepcopy
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from scripts.audit_brasier_constant_decision import inspect_precheck
from cora.reconfiguration.constant_witness_decision import constant_witness_decision


def sample():
    scene = {'features': [[1., 0.], [1., 1.], [1., 2.]],
             'experiments': [0, 1], 'means': [.5, .55], 'radii': [.1, .1],
             'costs': [0., .01, .02], 'baseline': 0, 'targets': [0, 1, 2],
             'structural_bound': .1}
    historical = {'methods': {'cora': 0}, 'adoption_authorized': False}
    return scene, historical


def test_precheck_reconstructs_binary64_boxes_and_matches_abstention():
    scene, historical = sample()
    calls = []

    def captured(**kwargs):
        calls.append(kwargs)
        return constant_witness_decision(**kwargs)

    out = inspect_precheck(scene, historical, precheck=captured)
    assert out['historical_model_witness'] and out['assumed_support_witness']
    assert out['historical_abstention_matches'] and out['suggested_index'] == 0
    assert Fraction(out['width_binary64_exact']) > 0
    assert len(calls) == 2 and 'return_bounds' not in calls[0]
    assert calls[1]['return_bounds'] == (0., 1.)
    np.testing.assert_array_equal(calls[0]['observation_lower'],
                                  np.asarray(scene['means']) - np.asarray(scene['radii']))
    np.testing.assert_array_equal(calls[0]['observation_upper'],
                                  np.asarray(scene['means']) + np.asarray(scene['radii']))


def test_precheck_refuses_disjoint_boxes_or_wrong_historical_decision():
    scene, historical = sample()
    scene['means'] = [.1, .9]
    with pytest.raises(ValueError, match='expected non-authorizing constant witness'):
        inspect_precheck(scene, historical)
    scene, historical = sample()
    historical['methods']['cora'] = 1
    with pytest.raises(ValueError, match='historical decision differs'):
        inspect_precheck(scene, historical)


def test_precheck_refuses_fabricated_witness_or_authorization():
    scene, historical = sample()

    def bad_value(**kwargs):
        out = constant_witness_decision(**kwargs)
        out['constant_value'] = .99
        return out

    with pytest.raises(ValueError, match='outside binary64 observations'):
        inspect_precheck(scene, historical, precheck=bad_value)

    def bad_guard(**kwargs):
        out = constant_witness_decision(**kwargs)
        out['adoption_authorized'] = True
        return out

    with pytest.raises(ValueError, match='expected non-authorizing constant witness'):
        inspect_precheck(scene, historical, precheck=bad_guard)


def test_precheck_refuses_nonfinite_or_negative_radii():
    scene, historical = sample()
    for radii in ([.1, -1.], [.1, float('nan')], [1.], [float('inf'), .1]):
        bad = deepcopy(scene)
        bad['radii'] = radii
        with pytest.raises(ValueError, match='invalid observations'):
            inspect_precheck(bad, historical)


def test_decimal_structural_bound_is_converted_and_finite():
    scene, historical = sample()
    scene['structural_bound'] = Decimal('0.1')
    assert inspect_precheck(scene, historical)['historical_abstention_matches']
    scene['structural_bound'] = Decimal('Infinity')
    with pytest.raises(ValueError, match='nonfinite structural bound'):
        inspect_precheck(scene, historical)
