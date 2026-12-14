import pytest
from cora.reconfiguration.prospective_assumptions import diagnose_h3

X = [[1,0,0],[1,1,0],[1,0,1],[1,1,1]]


def test_exact_additive_catalogue_compatible():
    r = diagnose_h3(X, [1,2,3,4], 0, [0]*4)
    assert r['status'] == 'compatible'
    assert r['reference_minimax_residual'] == pytest.approx(0, abs=1e-8)
    assert 'not established generally' in r['scope']


def test_interaction_detected_and_uncertainty_propagated():
    r = diagnose_h3(X, [0,0,0,4], .5, [.1]*4)
    assert r['reference_minimax_residual'] == pytest.approx(1)
    assert r['residual_interval'] == pytest.approx([.9,1.1])
    assert r['status'] == 'violation'
    assert diagnose_h3(X, [0,0,0,4], 1, [.1]*4)['status'] == 'uncertain'
    assert diagnose_h3(X, [0,0,0,4], 1.2, [.1]*4)['status'] == 'compatible'


def test_missing_reference_or_radii_and_invalid_values():
    assert diagnose_h3(X, None, .5)['status'] == 'unavailable'
    assert diagnose_h3(X, [0,0,0,4], .5)['status'] == 'uncertain'
    with pytest.raises(ValueError):
        diagnose_h3(X, [0,0,0,4], .5, [-1]*4)
